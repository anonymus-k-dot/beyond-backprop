import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.reuse_ncn import DATA, EXCHANGE, fixtures, train
from demos.continual_ncn import ContinualChat, READOUT
from demos.learned_chat_ncn import words
from ncn.reuse import Bindings, SharedReadout


class ReuseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"state.sqlite"

    def open(self, **options):
        chat = ContinualChat(self.path, **options)
        self.addCleanup(chat.close)
        return chat

    def test_readout_reproducible_and_reported_exchange_excluded(self):
        trained = train(DATA)
        self.assertEqual(trained.pack(), json.loads(READOUT.read_text(encoding="utf8")))
        self.assertLess(len(trained.edges), sum(map(len, trained.edges.values())))
        chat = self.open()
        first, follow = EXCHANGE
        for x in (first, follow):
            self.assertNotIn(words(x), [words(json.loads(s)["prompt"]) for s in
                                       DATA.read_text(encoding="utf8").splitlines()])
        self.assertRegex(chat.reply(first+"\\").lower(), r"^(hi|hey|hello)\b")
        self.assertEqual(chat.last_source, "shared")
        self.assertRegex(chat.reply(follow+"\\").lower(), "misunderstood|misread")
        self.assertEqual(chat.last_source, "shared")
        self.assertEqual(chat.status()["observations"], 0)
        for x in ["I am not fine", "hello I lost my job", "my friend said hello", "why are you sad"]:
            self.assertIsNone(trained.generate(words(x)))

    def test_graph_can_join_paths_without_an_input_reply_table(self):
        graph = SharedReadout()
        for x,y in [("alpha one", "a x y c"), ("alpha two", "a x y d"),
                    ("alpha three", "b x y e"), ("alpha four", "f x y e")]:
            graph.add(words(x), words(y))
        self.assertEqual(graph.generate(words("alpha")), ("a", "x", "y", "e"))
        self.assertIsNone(graph.generate(words("unknown")))

    def test_incremental_growth_shared_nodes_and_unseen_copy(self):
        chat = self.open()
        viewer = self.open()
        with patch("torch.autograd.backward", side_effect=AssertionError), \
             patch("torch.autograd.grad", side_effect=AssertionError):
            chat.learn("Zil landed.", "Please inspect zil now.")
            query = "Pax landed."
            viewer.sync()
            self.assertIsNone(viewer.bindings.resolve(words(query))[0])
            chat.learn("Kuz landed.", "Please inspect kuz now.")
            self.assertEqual(viewer.reply(query), "Please inspect pax now.")
            self.assertEqual(viewer.last_source, "composed")
            stats = viewer.status()
            self.assertLess(stats["shared_nodes"], stats["transition_links"])
            self.assertEqual(stats["shared_nodes"], chat.db.execute("SELECT count(*) FROM nodes").fetchone()[0])
            self.assertEqual(self.open().reply(query), "Please inspect pax now.")
            self.assertEqual(chat.status()["observations"], 2)
            chat.learn(query, "Run the special check.")
            self.assertEqual(viewer.reply(query), "Run the special check.")
            self.assertEqual(viewer.last_source, "continual")
            self.assertIsNone(viewer.bindings.resolve(words("Xil landed."))[0])

    def test_pooling_requires_agreement(self):
        chat = self.open()
        for w in ["locked", "shut"]:
            chat.learn(f"The gate is {w} today.", "Try the side entrance.")
        self.assertEqual(chat.reply("The gate is locked"), "Try the side entrance.")
        self.assertEqual(chat.last_source, "pooled")
        chat.learn("The gate is open today.", "Walk inside.")
        self.assertIsNone(chat.personal.generate(words("The gate is locked"), labels=chat.labels))

    def test_new_seed_same_objects_multiple_relations(self):
        stream, tasks, unknown = fixtures(1268)
        chat = self.open()
        for x,y in stream:
            chat.learn(x,y)
        reloaded = self.open()
        for rows in tasks.values():
            for x,y in rows:
                self.assertEqual(words(reloaded.reply(x)), words(y))
                self.assertEqual(reloaded.last_source, "composed")
        for x in unknown:
            self.assertEqual(reloaded.bindings.resolve(words(x)), (None, True))

    def test_require_multiple_agreements_and_veto_conflicting_peers(self):
        b = Bindings()
        def teach(x,y):
            b.add(words(x), tuple(words(y)))
        q = words("Locate tree")
        for item, code in [("rock", "east"), ("fern", "west"), ("tree", "north")]:
            teach(f"Find {item}", code)
        teach("Locate rock", "east")
        teach("Locate sun", "up")
        self.assertIsNone(b.resolve(q)[0])
        teach("Locate fern", "west")
        self.assertEqual(b.resolve(q)[0], ("north",))
        teach("Find sun", "down")
        self.assertEqual(b.resolve(q), (None, True))

    def test_feature_transfer_tracks_evidence_and_stops_on_contradiction(self):
        for reading, expected in [("violet", "soft"), ("indigo", "loud")]:
            chat = ContinualChat(":memory:")
            self.addCleanup(chat.close)
            for name, signal, sound in [("al", "violet", "soft"), ("bo", "violet", "soft"),
                                        ("ce", "indigo", "loud"), ("di", "indigo", "loud")]:
                chat.learn(f"Probe {name}", signal)
                chat.learn(f"Tap {name}", sound)
            q = "Tap es"
            self.assertEqual(chat.bindings.resolve(words(q)), (None, True))
            chat.learn("Probe es", reading)
            self.assertEqual(chat.reply(q).lower(), expected)
            self.assertEqual(chat.last_source, "composed")
            chat.learn("Probe fo", "indigo")
            chat.learn("Tap fo", "soft")
            self.assertEqual(chat.bindings.resolve(words(q)), (None, True))

    def test_v1_recovery_and_mixed_format_restart(self):
        chat = self.open(reuse=False)
        chat.learn("Signal red", "Observe red.")
        chat.learn("Go go now", "Ready.")
        chat.learn("Hello", "Welcome back.")
        chat.close()
        updated = self.open()
        self.assertEqual(updated.status()["indexed_examples"], 2)
        updated.learn("Signal blue", "Observe blue.")
        restored = self.open()
        self.assertEqual(restored.reply("Signal magenta"), "Observe magenta.")
        self.assertEqual(restored.reply("Go go now"), "Ready.")
        self.assertEqual(restored.reply("Hello"), "Welcome back.")
        with self.assertRaisesRegex(ValueError, "format"):
            self.open(reuse=False)

    def test_snapshot_priority_and_atomic_rollback(self):
        chat = self.open()
        expected = chat.reply("Hello")
        chat.reply("Goodbye")
        chat.learn("Hello")
        self.assertEqual(chat.last_prompt, "Goodbye")
        chat.learn("Hello there", "Overridden.")
        self.assertEqual(self.open().reply("Hello"), expected)
        chat.db.execute("""CREATE TRIGGER reject_birth BEFORE INSERT ON births
                           BEGIN SELECT RAISE(ABORT, 'rollback'); END""")
        before = chat.status()
        count = chat.db.execute("SELECT count(*) FROM nodes").fetchone()
        with self.assertRaises(sqlite3.IntegrityError):
            chat.learn("What happened?", "A unique sequence of words.")
        self.assertEqual(chat.db.execute("SELECT count(*) FROM nodes").fetchone(), count)
        self.assertEqual(self.open().status(), before)
