from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self._action_horizon = model.action_horizon
        self._action_dim = model.action_dim
        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._rng = rng or jax.random.key(0)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}

    @override
    def _infer(self, obs: dict, num_samples: int) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        sample_kwargs = self._sample_kwargs
        sample_kwargs["guidance_scale"]  = obs.pop("guidance_scale", 1.)
        sample_kwargs["cfg_method_idx"]  = {
            "cfg": 0,
            "cfg_zero_star": 1,
            "cfg_pp": 2,
        }[obs.pop("cfg_method", "cfg")]

        edit = obs.pop(
            "edit", 
            {
                "actions": np.zeros((self._action_horizon, self._action_dim)), 
                "inpainting_mask": np.zeros((self._action_horizon), dtype=bool)
            }
        )
        

        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(
            lambda x: jnp.repeat(jnp.asarray(x)[np.newaxis, ...], num_samples, axis=0),
            inputs
        )
        
        # move numpy arrays from obs to edit
        if len(edit["actions"].shape) == 2:
            edit["actions"] = np.repeat(edit["actions"][np.newaxis, ...], num_samples, axis=0)
        if len(edit["inpainting_mask"].shape) == 1:
            edit["inpainting_mask"] = np.repeat(edit["inpainting_mask"][np.newaxis, ...], num_samples, axis=0)
            
        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                edit[k] = np.repeat(v[np.newaxis, ...], num_samples, axis=0)
            elif num_samples == 1:
                edit[k] = v
        edit_inputs = jax.tree.map(lambda x: x, edit)
        edit_inputs = self._input_transform(edit_inputs)
        edit_inputs = jax.tree.map(lambda x: jnp.asarray(x), edit_inputs)
        start_time = time.monotonic()
        self._rng, sample_rng = jax.random.split(self._rng)
        actions, denoising_log = self._sample_actions(
            sample_rng, 
            _model.Observation.from_dict(inputs),  
            _model.Edits.from_dict(edit_inputs),
            **sample_kwargs
        )
        outputs = {
            "state": inputs["state"],
            "actions": actions,
            "denoising_log": denoising_log,
        }
        # Unbatch and convert to np.ndarray.
        outputs = jax.tree.map(lambda x: np.asarray(x), outputs)
        model_time = time.monotonic() - start_time
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs
    
    def sample(self, obs: dict, edit: dict, num_samples: int) -> dict:  # type: ignore[misc]
        return self._infer({**obs, "edit": edit}, num_samples)

    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        outputs = self._infer(obs, num_samples=1)
        for k, v in outputs.items():
            if isinstance(v, np.ndarray) and v.shape and v.shape[0] == 1:
                outputs[k] = v[0]
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
