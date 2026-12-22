# A trial for each neuron

For a minibatch, compute the current logits and loss once. Draw a perturbation for each neuron's incoming weights. For each perturbation, calculate the loss that would result from changing only that neuron. Retain changes that lower the loss, then apply them together.

For a hidden neuron, the change in its activation times its outgoing weights gives the change in logits. For an output neuron, only its own logit changes. This allows many independent trials to share a forward pass.

Two individually helpful changes can interfere. The optional `merge_check` evaluates their joint effect and rejects the whole update if it fails to improve the objective.
