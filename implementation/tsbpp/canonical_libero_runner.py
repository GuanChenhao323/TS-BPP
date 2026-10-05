"""Native runner hook: inject one canonical task view; do not copy runner.run.

Requires the normal LIBERO environment/assets. Local tests cover selection and
the constructor contract; a real simulation rollout must validate integration.
R0 keeps the native observation/action convention. R1 requires an explicit,
reviewed causal sidecar for every selected prompt episode. Held-out R1 prompts
use the separate eval-only contract; training sidecars never admit TEST.
"""

from pathlib import Path

from behavior_prompting.train_network.env_runner.libero_image_runner import LiberoImageRunner

from tsbpp.canonical_libero_dataset import replay_options_from_shape_meta, select_experiment_episodes
from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests


class CanonicalLiberoRunner(LiberoImageRunner):
    def __init__(self, *, manifest_paths, task_uids, train_episode_uids,
                 dataset_path, shape_meta, is_seen=True,
                 expected_train_demos=20, expected_val_demos=5,
                 path_overrides=None, max_open_files=8,
                 time_protocol="r0_native", causal_sidecar_manifest=None,
                 causal_sidecar_sha256=None, eval_causal_sidecar_manifest=None,
                 eval_causal_sidecar_sha256=None, **native_args):
        eval_sidecar = (eval_causal_sidecar_manifest is not None or eval_causal_sidecar_sha256 is not None)
        if eval_sidecar and (is_seen or time_protocol != "r1_post_action"
                             or causal_sidecar_manifest is not None or causal_sidecar_sha256 is not None):
            raise ValueError("Eval-only sidecars require unseen R1 and cannot mix with training sidecars")
        if time_protocol == "r1_post_action" and not is_seen and not eval_sidecar:
            raise ValueError("Held-out R1 requires an explicit evaluation-only sidecar")
        refs = select_experiment_episodes(
            episode_refs_from_manifests(manifest_paths, path_overrides=path_overrides),
            task_uids=task_uids, train_episode_uids=train_episode_uids,
            expected_train_demos=expected_train_demos, expected_val_demos=expected_val_demos)
        path = str(Path(dataset_path).resolve())
        matching = tuple(e for e in refs if e.path == path)
        identities = {e.task_uid for e in matching}
        if len(identities) != 1:
            raise ValueError("dataset_path must match exactly one permitted canonical task UID")
        task_uid = next(iter(identities))
        if any(e.path != path for e in refs if e.task_uid == task_uid):
            raise ValueError("A canonical task UID must resolve to exactly one HDF5 file")
        role = "train" if is_seen else "test"
        # The native prompt dataset is instantiated inside run(); it must not
        # accidentally tokenize UID grouping keys for a combined language prompt.
        language_enabled = not shape_meta["obs"]["task_language"].get("ignore_by_policy", False)
        goal_enabled = "goal_image" in shape_meta["obs"] and not shape_meta["obs"]["goal_image"].get("ignore_by_policy", False)
        if language_enabled and (shape_meta.get("use_prompting", False) or goal_enabled):
            raise NotImplementedError("Combined language and demonstration/goal prompting needs a native-run tokenizer hook")
        view_options = replay_options_from_shape_meta(shape_meta, max_open_files)
        if time_protocol == "r1_post_action":
            if goal_enabled:
                raise ValueError("R1 goal-image prompting requires an explicit real-terminal adapter")
            if eval_sidecar:
                if eval_causal_sidecar_manifest is None or eval_causal_sidecar_sha256 is None:
                    raise ValueError("Eval-only R1 requires both the manifest and its pinned SHA256")
                from tsbpp.causal_eval_replay import EvalCausalReplayContract
                contract = EvalCausalReplayContract(eval_causal_sidecar_manifest,
                                                   expected_sha256=eval_causal_sidecar_sha256)
                contract.validate_task_episodes(matching)
            else:
                from tsbpp.causal_replay import CausalReplayContract
                contract = CausalReplayContract(causal_sidecar_manifest, expected_sha256=causal_sidecar_sha256)
            view_options.update(time_protocol=time_protocol, causal_contract=contract)
        elif time_protocol != "r0_native" or causal_sidecar_manifest is not None or causal_sidecar_sha256 is not None:
            raise ValueError("R0 uses no causal sidecar; R1 requires an explicit reviewed contract")
        view = Hdf5ReplayView(matching, roles=(role,), task_uids=(task_uid,), **view_options)
        try:
            super().__init__(dataset_path=path, shape_meta=shape_meta, is_seen=is_seen, **native_args)
        except Exception:
            view.close()
            raise
        # The parent constructor sets this to None. Its unchanged run() forwards
        # this buffer to both prompt and goal-image datasets, bypassing all caches.
        self.replay_buffer = view
        self.canonical_task_uid = task_uid
