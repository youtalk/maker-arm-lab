"""LeRobot's guided RTC step without autograd (LeRobot 0.7.1, ``RTCProcessor.denoise_step``).

LeRobot takes the step's correction from autograd: the gradient of ``x1_t = x_t - time * v_t``
with respect to ``x_t``, weighted by the error against the chunk before. It marks ``x_t`` as
needing a gradient only after ``v_t`` is computed, so ``v_t`` is a constant of that graph, the
Jacobian is the identity and the correction is the error itself. No gradient passes the model.

``install`` replaces the step of a processor by that closed form: the same operations in the
same order on the same values, so the velocity is equal to the bit (test_rtc_closed.py, in the
pi venv, against LeRobot's own step and through ``euler_integrate``). What it leaves out is the
step's host work: the weights built on the CPU and moved to the device at every step, and a pass
of the autograd engine. It also needs no grad mode, so the forward can run under
``torch.inference_mode`` like a forward without RTC.

The closed form holds while LeRobot's step computes ``v_t`` before it marks ``x_t``; the test
pins that order in LeRobot's source. A LeRobot that takes the gradient through the model needs
autograd again, and this module must then not be installed.
"""


def guidance_weight(config, time):
    """LeRobot's guidance weight of ``time`` (a float), by its arithmetic: a 0-dim CPU tensor."""
    import torch

    top = torch.as_tensor(config.max_guidance_weight)
    tau = torch.as_tensor(1 - time)
    squared = (1 - tau) ** 2
    inv_r2 = (squared + tau**2) / squared
    c = torch.nan_to_num((1 - tau) / tau, posinf=top)
    return torch.minimum(torch.nan_to_num(c * inv_r2, posinf=top), top)


def padded_leftover(prev, x_t):
    """``prev`` with LeRobot's zero padding to the chunk ``x_t`` (rows and width), batched."""
    import torch

    if prev.dim() < 3:
        prev = prev.unsqueeze(0)
    rows, width = x_t.shape[-2], x_t.shape[-1]
    if prev.shape[1] < rows or prev.shape[2] < width:
        padded = torch.zeros(prev.shape[0], rows, width, device=x_t.device)
        padded[:, : prev.shape[1], : prev.shape[2]] = prev
        prev = padded
    return prev


def install(processor):
    """``processor`` (a LeRobot RTCProcessor) with its ``denoise_step`` in closed form."""
    config = processor.rtc_config
    weights_of, gains = {}, {}

    def gain(time, device):
        key = (float(time), device)
        if key not in gains:
            weight = guidance_weight(config, time)
            gains[key] = (weight, weight.to(device))
        return gains[key]

    def denoise_step(
        x_t,
        prev_chunk_left_over,
        inference_delay,
        time,
        original_denoise_step_partial,
        execution_horizon=None,
    ):
        if prev_chunk_left_over is None:
            return original_denoise_step_partial(x_t)
        squeezed = x_t.dim() < 3
        if squeezed:
            x_t = x_t.unsqueeze(0)
        if execution_horizon is None:
            execution_horizon = config.execution_horizon
        execution_horizon = min(execution_horizon, prev_chunk_left_over.shape[-2])
        prev = padded_leftover(prev_chunk_left_over, x_t)
        if prev.shape != x_t.shape:
            raise ValueError("The padded previous chunk must be the same size as the input tensor")
        rows = x_t.shape[1]
        key = (inference_delay, execution_horizon, rows, x_t.device)
        if key not in weights_of:
            weights = processor.get_prefix_weights(inference_delay, execution_horizon, rows)
            weights_of[key] = weights.to(x_t.device).unsqueeze(0).unsqueeze(-1)
        weights = weights_of[key]

        v_t = original_denoise_step_partial(x_t)
        x1_t = x_t - time * v_t
        err = (prev - x1_t) * weights
        host_weight, weight = gain(time, x_t.device)
        result = v_t - weight * err

        correction = err
        if squeezed:
            result, correction = result.squeeze(0), correction.squeeze(0)
            x1_t, err = x1_t.squeeze(0), err.squeeze(0)
        processor.track(
            time=time,
            x1_t=x1_t,
            correction=correction,
            err=err,
            weights=weights,
            guidance_weight=host_weight,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
        )
        return result

    processor.denoise_step = denoise_step
    return processor
