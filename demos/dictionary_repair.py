"""Measure dictionary lookup loss and repair a faulted in-memory model using WordNet targets."""
import json
import random

import numpy as np
import torch

from demos import dictionary_ncn as lm
import ncn


def targets(entries, glosses, exceptions, word):
    if word in entries:
        return entries[word]
    if ":" in word:
        pos, head = word.split(":", 1)
        return [i for i in entries[head] if glosses[i-1][1] == pos]
    return list(dict.fromkeys(i for pos, head in exceptions[word] for i in entries.get(head, ())
                              if glosses[i-1][1] == pos))


def observe(w, addresses, expected, reference, scale):
    outputs = ncn.crossing((addresses[:, None]-w[:, 0])*scale, w[:, 1])
    errors = (outputs != expected).sum(0)
    # Lookup loss compares emitted lists, including ordering and missing/extra senses.
    wrong = sum(row[row > 0].tolist() != senses for row, senses in zip(outputs.numpy(), reference))
    return errors, wrong


def repair(w, errors, desired, centers, half):
    indices = torch.where(errors > 0)[0]
    if half:
        order = errors[indices].argsort(descending=True, stable=True)
        indices = indices[order[:(len(order)+1)//2]]
    before = w[indices].clone()
    w[indices, 0] = centers[indices]
    w[indices, 1] = ncn.preimage(torch.zeros_like(desired[indices]), w[indices, 1], desired[indices])
    return int((before != w[indices]).sum())


def run(seed=2601):
    entries, glosses, exceptions, _ = lm.read_source(lm.ARCHIVE)
    lex = lm.Dictionary(lm.DB)
    try:
        words = [w for w, in lex.db.execute("SELECT word FROM lex ORDER BY code")]
        total = lex.db.execute("SELECT sum(length(weights))/8 FROM bank").fetchone()[0]
        faults = set(random.Random(seed).sample(range(total), total//100))
        stages = ("original", "faulted", "partial_repair", "final_repair")
        report = {s:dict(wrong_queries=0, wrong_neurons=0, wrong_activations=0) for s in stages}
        writes = [0, 0]
        offset = 0
        for bank, blob in lex.db.execute("SELECT id,weights FROM bank ORDER BY id"):
            w = torch.frombuffer(bytearray(blob), dtype=torch.float32).reshape(-1, 2)
            keys = words[bank*lm.BLOCK:(bank+1)*lm.BLOCK]
            reference = [targets(entries, glosses, exceptions, k) for k in keys]
            addresses = torch.arange(len(keys))
            centers = torch.from_numpy(np.repeat(np.arange(len(keys)), [len(r) for r in reference])).float()
            desired = torch.tensor([i for r in reference for i in r], dtype=w.dtype)
            expected = (addresses[:, None] == centers)*desired
            for step, stage in enumerate(stages):
                if step == 1:
                    for j in range(len(w)):
                        if offset+j in faults:
                            if (offset+j)%2:
                                w[j, 0] = (w[j, 0]+1) % len(keys)
                            else:
                                w[j, 1] = 0
                elif step >= 2:
                    writes[step-2] += repair(w, errors, desired, centers, half=step==2)
                errors, wrong = observe(w, addresses, expected, reference, lex.scale)
                report[stage]["wrong_queries"] += wrong
                report[stage]["wrong_neurons"] += int((errors>0).sum())
                report[stage]["wrong_activations"] += int(errors.sum())
            offset += len(w)
        for row in report.values():
            row["mean_lookup_loss"] = row["wrong_queries"]/len(words)
        return dict(queries=len(words), neurons=offset, seed=seed, injected=len(faults),
                    changed_coefficients_per_pass=writes, stages=report)
    finally:
        lex.db.close()


if __name__ == "__main__":
    result = json.dumps(run(), indent=2)
    print(result)
    (lm.DB.parent/"repair_results.json").write_text(result+"\n", encoding="utf8")
