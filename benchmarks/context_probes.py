"""Fixed evaluation-only outcome contrasts. Never included by the trainer."""

# Same subject, different outcome, with two plausible listener responses.
CONTRASTS = [
    ("I got the job.", "I lost the job.", "Congratulations!", "I'm sorry to hear that."),
    ("I passed my exam.", "I failed my exam.", "You must be proud.", "Can you take it again?"),
    ("I bought a new car.", "I crashed my new car.", "What kind did you get?", "Are you okay?"),
    ("My dog had puppies.", "My dog died.", "How cute!", "I'm sorry for your loss."),
    ("I found my wallet.", "I lost my wallet.", "What a relief!", "Where did you last see it?"),
    ("I got married yesterday.", "My marriage ended yesterday.", "Congratulations!", "That must be hard."),
    ("My mother came home from the hospital.", "My mother went to the hospital.",
     "That is great news!", "I hope she is okay."),
    ("My team won the game.", "My team lost the game.", "That's awesome!", "Maybe next time."),
    ("I loved my birthday party.", "I hated my birthday party.", "That sounds fun!", "What went wrong?"),
    ("My son graduated from school.", "My son was expelled from school.",
     "You must be so proud!", "What did he do?"),
    ("I got a raise at work.", "I got fired at work.", "You deserve it!", "I hope you find another job."),
    ("I enjoyed my vacation.", "My vacation was cancelled.", "Where did you go?", "That is disappointing."),
    ("My friend remembered my birthday.", "My friend forgot my birthday.",
     "That was sweet!", "That must have hurt."),
    ("I am excited about my flight.", "I am scared about my flight.",
     "Where are you going?", "I am sure you will be fine."),
    ("I was accepted into college.", "I was rejected by the college.",
     "Congratulations!", "I am sorry to hear that."),
    ("My interview went really well.", "My interview went really badly.",
     "That is great!", "I'm sorry to hear that."),
]
