"""Exactness checks for the steering hook on the real model (skipped if the model is not cached)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def model_tok():
    from mlx_lm import load
    try:
        return load("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"model unavailable: {e}")


def _ids(tok):
    from hunch.prompting import prompt_ids
    return prompt_ids(tok, "What is 2+3?", "Qwen/Qwen2.5-1.5B-Instruct")


def test_zero_vector_and_removal_are_exact(model_tok):
    from hardmode.steer import clear_all, set_steering
    model, tok = model_tok
    x = mx.array(_ids(tok))[None]
    ref = model(x)
    d = model.args.hidden_size
    set_steering(model, 17, np.zeros(d, np.float32))
    same = model(x)
    set_steering(model, 17, None)
    back = model(x)
    clear_all(model)
    assert mx.array_equal(ref, same).item() and mx.array_equal(ref, back).item()


def test_block_output_shifts_by_vec(model_tok):
    from hardmode.steer import clear_all, set_steering
    from hunch.model_io import forward_capture
    model, tok = model_tok
    ids = _ids(tok)
    d = model.args.hidden_size
    vec = np.random.default_rng(0).standard_normal(d).astype(np.float32) * 2
    h0, l0 = forward_capture(model, ids, [16, 17])
    set_steering(model, 17, vec)
    h1, l1 = forward_capture(model, ids, [16, 17])
    clear_all(model)
    # layer 16 (before the hook) untouched; layer 17 output shifted by exactly vec (bf16 rounding aside)
    assert mx.array_equal(h0[16], h1[16]).item()
    base = np.array(h0[17].astype(mx.float32))
    diff = np.array(h1[17].astype(mx.float32)) - base
    # bf16 keeps 8 significant bits: allow one rounding step at each value's own magnitude
    tol = 0.02 + 2.0 ** -7 * (np.abs(base) + np.abs(vec[None, :]))
    err = np.abs(diff - vec[None, :])
    assert (err <= tol).all(), (err - tol).max()
    assert np.median(err) < 0.01
    assert not mx.array_equal(l0, l1).item()  # and it changes the output


def test_set_steering_replaces_not_stacks(model_tok):
    from hardmode.steer import Steered, clear_all, set_steering
    model, tok = model_tok
    d = model.args.hidden_size
    set_steering(model, 17, np.ones(d, np.float32))
    set_steering(model, 17, np.ones(d, np.float32) * 2)
    blk = model.model.layers[16]
    assert isinstance(blk, Steered) and not isinstance(blk.block, Steered)
    assert float(blk.vec[0].item()) == 2.0
    clear_all(model)
    assert not any(isinstance(b, Steered) for b in model.model.layers)


def test_model_call_path_is_steered(model_tok):
    """batch_generate calls model(inputs, cache): steering must change those logits too."""
    from hardmode.steer import clear_all, set_steering
    model, tok = model_tok
    x = mx.array(_ids(tok))[None]
    ref = model(x)
    set_steering(model, 17, np.ones(model.args.hidden_size, np.float32))
    steered = model(x)
    clear_all(model)
    assert not mx.array_equal(ref, steered).item()
    assert mx.array_equal(ref, model(x)).item()
