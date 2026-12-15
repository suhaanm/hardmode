from hardmode.behaviour import counts, repetition


def test_counts():
    c = counts("Let's verify: 2+3=5. Wait, let me reconsider. We double-check the answer. It might be 5.")
    assert c["verify"] == 2 and c["rethink"] == 2 and c["hedge"] == 1 and c["give_up"] == 0
    assert counts("Let's check the answer by substitution.")["verify"] == 1


def test_trial_and_error_is_not_verification():
    assert counts("Let's check each number individually: 2 works, 3 fails.")["verify"] == 0
    assert counts("Let's rewrite the equation. Let's recall the formula.")["rethink"] == 0


def test_give_up_only_in_conclusion():
    early = "For a = 2 there are no integer solutions. " + "x" * 500 + r" So the answer is \boxed{3}."
    assert counts(early)["give_up"] == 0
    assert counts("Therefore the value cannot be determined.")["give_up"] == 1
    assert counts("The waitress checked in.")["rethink"] == 0  # word boundaries
    assert counts("casino solutions")["give_up"] == 0
    assert counts("- $35$ is impossible: the only values are 1 and 2.")["give_up"] == 0
    assert counts("This is impossible due to the constraints.")["give_up"] == 1


def test_repetition():
    assert repetition([1, 2, 3, 4, 5, 6]) == 0
    assert repetition([1, 2, 3, 4] * 3) > 0.5
