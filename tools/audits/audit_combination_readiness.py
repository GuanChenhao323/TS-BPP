"""Read-only Combination metadata/numeric-clock audit; never read RGB or weights.

Writes only a new audit directory. No simulator imports, normalization fitting,
semantic labels, collection, training, data/config edits or compatibility path.
"""

import sys
from pathlib import Path

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import pickle
import subprocess
import unittest

import h5py
import numpy as np
import yaml


FIELDS = {"actions": (7,), "obs/ee_pos": (3,),
          "obs/ee_ori": (3,), "obs/gripper_states": (2,), "obs/joint_states": (7,),
          "obs/agentview_rgb": (128,128,3), "obs/eye_in_hand_rgb": (128,128,3),
          "rewards": (), "dones": ()}
PREFIX = "austinpatel/libero_gen_spatial_combination_hdf5::"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_indices(arrays, length):
    require(type(length) is int and length >= 2,"R1 supervised source length must be at least two")
    require(set(arrays) == {"obs_source_index", "act_source_index", "history_end_index",
            "action_has_stored_pre_obs", "terminal_obs_source_index"}, "Unexpected sidecar schema")
    expected = np.arange(length - 1, dtype=np.int64)
    for key, value in (("obs_source_index",expected), ("act_source_index",expected+1),
                       ("history_end_index",expected)):
        require(arrays[key].dtype == np.int64 and np.array_equal(arrays[key],value), key+" mismatch")
    availability = arrays["action_has_stored_pre_obs"]
    terminal = arrays["terminal_obs_source_index"]
    require(availability.dtype == np.bool_ and availability.shape == (length,)
            and not availability[0] and availability[1:].all(), "Pre-observation availability mismatch")
    require(terminal.dtype == np.int64 and terminal.shape == () and int(terminal) == length-1,
            "Terminal index mismatch")


def load_bundle(base):
    path = base / "manifest.json"
    manifest = json.loads(path.read_text())
    require(manifest["status"] == "complete", "Incomplete clock bundle")
    for name_key, hash_key in (("episodes_jsonl","episodes_jsonl_sha256"),
            ("time_evidence_jsonl","time_evidence_jsonl_sha256"),
            ("source_snapshot_file","source_snapshot_sha256")):
        require(sha(base/manifest[name_key]) == manifest[hash_key], "Clock bundle file hash mismatch")
    entries = [json.loads(line) for line in (base/manifest["episodes_jsonl"]).read_text().splitlines()]
    evidence = [json.loads(line) for line in (base/manifest["time_evidence_jsonl"]).read_text().splitlines()]
    selected = [entry for entry in entries if entry["task_uid"].startswith(PREFIX)]
    selected_evidence = [entry for entry in evidence if entry["task_uid"].startswith(PREFIX)]
    require(len({entry["source_uid"] for entry in selected}) == len(selected), "Duplicate Combination clock UID")
    require(len({entry["source_uid"] for entry in selected_evidence}) == len(selected_evidence),
            "Duplicate Combination time-evidence UID")
    return {entry["source_uid"]: entry for entry in selected}, \
           {entry["source_uid"]: entry for entry in selected_evidence}, \
           {"path":str(path), "sha256":sha(path), "combination_episodes":len(selected),
            "evidence_type":manifest["evidence_type"],
            "per_uid_rgb_verified":manifest["per_uid_rgb_verified"],
            "semantic_labels_generated":manifest["semantic_labels_generated"],
            "protocol_assumption":manifest["protocol_assumption"]}


def audit_file(item, canonical_root, clock_base, clocks, evidence):
    path = canonical_root/item["relative_path"]
    manifest_path = Path(str(path)+".manifest.json")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    require(manifest["status"] == "success" and manifest["verified"] is True
            and manifest["canonical_published"] is True, "Canonical publication not verified")
    require(manifest["task_uid"] == item["task_uid"] and manifest["split"] == item["split"]
            and manifest["source_sha256"] == item["source_sha256"]
            and manifest["source"]["revision"] == item["revision"], "Official source identity mismatch")
    stat = path.stat()
    require(stat.st_size == manifest["canonical"]["bytes"], "Canonical byte count mismatch")
    source = Path(manifest["source"]["path"])
    source_stat = source.stat() if source.is_file() else None
    names = manifest["selection"]["source_demo_names"]
    ranked = sorted(names, key=lambda name: hashlib.sha256(json.dumps([42,item["task_uid"],name],
                                          ensure_ascii=False,separators=(",",":")).encode()).hexdigest())
    expected_roles = {"train":ranked[5:25], "val":ranked[:5], "test":[]} if item["split"] == "train" \
                     else {"train":[],"val":[],"test":ranked}
    require(manifest["selection"]["partitions"] == expected_roles, "Deterministic source-role selection changed")
    episodes = manifest["episodes"]
    require(len({entry["episode_uid"] for entry in episodes}) == len(episodes), "Duplicate canonical UID")
    result = {"task_uid":item["task_uid"],"split":item["split"],"canonical_path":str(path),
        "canonical_bytes":stat.st_size,"canonical_mtime_ns":stat.st_mtime_ns,
        "manifest_path":str(manifest_path),"manifest_sha256":hashlib.sha256(raw).hexdigest(),
        "canonical_sha256_recorded":manifest["canonical"]["sha256"],
        "source_revision":item["revision"],"source_sha256_recorded":item["source_sha256"],
        "source_path":str(source),"source_original_currently_exists":source_stat is not None,
        "source_original_bytes_match_receipt":None if source_stat is None else source_stat.st_size == item["source_bytes"],
        "source_demo_count_recorded":len(names),"language":manifest["language"],"episodes":[],
        "payload_hash_verification":"historical converter hashes + current size/mtime; no fresh RGB/full-HDF5 hash"}
    with h5py.File(path,"r") as file:
        require(set(file["data"]) == {entry["demo_key"] for entry in episodes}, "HDF5/manifest episode set differs")
        env = json.loads(file["data"].attrs["env_args"])["env_kwargs"]
        result["environment"] = {key:env[key] for key in ("control_freq","camera_heights","camera_widths")}
        result["environment"]["control_delta"] = env["controller_configs"]["control_delta"]
        require(env["control_freq"] == 20 and env["controller_configs"]["control_delta"] is True,
                "Native Combination control metadata differs")
        for entry in episodes:
            uid, length = entry["episode_uid"], entry["length"]
            require(uid == item["task_uid"]+"::"+entry["demo_key"]
                    and entry["demo_key"] in expected_roles[entry["role"]], "Episode identity/role differs")
            group = file["data"][entry["demo_key"]]
            schemas = {}
            fields = dict(FIELDS)
            if "abs_actions" in group:
                fields["abs_actions"] = (7,)
            for key, shape in fields.items():
                value = group[key]
                require(value.shape == (length,*shape), "Field shape mismatch: "+key)
                schemas[key] = {"shape":list(value.shape),"dtype":str(value.dtype)}
                if "rgb" in key:
                    require(value.dtype == np.uint8, "RGB dtype differs")
                else:
                    require(np.isfinite(value[:]).all(), "Nonfinite numeric field: "+key)
            for key in ("states","robot_states"):
                require(group[key].shape[0] == length, key+" length mismatch")
                schemas[key] = {"shape":list(group[key].shape),"dtype":str(group[key].dtype)}
            state_clock = group["states"][:,0]
            require(np.isfinite(state_clock).all() and np.allclose(np.diff(state_clock),.05,rtol=0,atol=1e-8),
                    "Native20Hz state clock differs")
            require(uid in clocks and uid in evidence, "Missing actual Combination UID clock/evidence")
            clock, proof = clocks[uid], evidence[uid]
            require(clock["role"] == entry["role"] and clock["raw_length"] == length
                    and clock["source_hash"] == result["manifest_sha256"]
                    and clock["canonical_sha256_recorded"] == result["canonical_sha256_recorded"]
                    and clock["source_path"] == str(path)
                    and clock["source_stat"] == {"mtime_ns":stat.st_mtime_ns,"size_bytes":stat.st_size},
                    "Clock source/role/stat binding differs")
            require(proof["status"] == "passed" and proof["layout_verified"] is True,
                    "Time-evidence review not passed")
            indices = proof["layout"]["flattened_indices"]
            require(np.array_equal(group["states"][1:,indices],group["obs/joint_states"][:-1]),
                    "Full-sequence joint +1 ordering differs")
            require(state_clock[0] == proof["state_time"]["first"]
                    and state_clock[-1] == proof["state_time"]["last"], "State-clock evidence endpoints differ")
            arrays_path = clock_base/clock["arrays_path"]
            array_bytes = arrays_path.read_bytes()
            require(hashlib.sha256(array_bytes).hexdigest() == clock["arrays_sha256"], "Clock NPZ hash mismatch")
            with np.load(io.BytesIO(array_bytes),allow_pickle=False) as stored:
                verify_indices({key:stored[key] for key in stored.files},length)
            result["episodes"].append({"uid":uid,"demo_key":entry["demo_key"],"role":entry["role"],
                "length":length,"causal_query_count":length-1,"clock_indices_verified":True,
                "joint_plus_one_verified":True,"state_clock20Hz_verified":True,
                "seed_present":"seed" in group.attrs,"model_xml_present":"model_file" in group.attrs,
                "init_state_present":"init_state" in group.attrs,"schemas":schemas,
                "abs_actions_present":"abs_actions" in group,
                "clock_npz_sha256":clock["arrays_sha256"],
                "per_uid_rgb_verified":clock["per_uid_rgb_verified"],
                "terminal_success":clock["terminal_success"],
                "semantic_labels_generated":clock["effect_labels_generated"]})
    after = path.stat()
    require((after.st_size,after.st_mtime_ns) == (stat.st_size,stat.st_mtime_ns)
            and manifest_path.read_bytes() == raw,"Source changed during read-only audit")
    return result


def frozen_integrity(checks):
    require(bool(checks) and all(checks.values()),"Frozen baseline source receipt drift/incomplete coverage")


def add_uid_issue(report, actual_train, actual_val, expected_train, expected_val):
    same = actual_train == expected_train and actual_val == expected_val
    report["baseline_same_train_validation_uids_verified"] = same
    if not same:
        report["errors"].append({"scope":"baseline_UID_binding","error":"Canonical/sidecar TRAIN/VAL set differs from baseline"})


def audit_baseline(root, combination_uids, test_uids):
    run = root/"runs/bpp_r1_combination164_13epochs_seed0_20261001"
    selection = json.loads((run/"selection.json").read_text())
    cfg = yaml.safe_load((run/"resolved_config.yaml").read_text())
    require(set(selection["task_uids"]) == combination_uids,"Baseline TRAIN task set differs")
    require(hashlib.sha256(json.dumps(selection,sort_keys=True).encode()).hexdigest()
            == cfg["training_state"]["protocol"]["selection_sha256"],"Baseline selection hash differs")
    progress = [json.loads((run/f"progress.rank{rank}.json").read_text()) for rank in range(6)]
    result_path = root/"audit/formal_combination_eval_20261001_v1/result.json"
    result = json.loads(result_path.read_text())
    require(len(result["tasks"]) == len(test_uids)
            and {task["task_uid"] for task in result["tasks"]} == test_uids,"R1 TEST task set/count differs")
    for task in result["tasks"]:
        name = Path(task["task_uid"].split("::",1)[1]).name.removesuffix("_demo.hdf5")
        prefix = "score/test/libero_spatial_selected_combinations_view/"+name+"_"
        keys = {key for key in task["metrics"] if key.startswith("score/test/")}
        require(keys == {prefix+str(index) for index in range(50)},"R1 TEST task does not have each init index0..49 exactly")
    scores = [value for task in result["tasks"] for key,value in task["metrics"].items() if key.startswith("score/test/")]
    require(len(scores) == 500 and all(value in (0,1) for value in scores),"Incomplete/nonbinary R1 raw outcomes")
    require(result["strict_loading"] == {"missing":[],"unexpected":[]},"Historical strict load did not pass")
    normalizer_path = run/"normalizer.pkl"
    with normalizer_path.open("rb") as stream:
        normalizer = pickle.load(stream)
    state = normalizer.state_dict()
    require(all(bool(value.isfinite().all()) for value in state.values()),"Nonfinite baseline normalizer")
    digest = hashlib.sha256()
    for name,tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode());digest.update(str((tensor.shape,tensor.dtype)).encode())
        digest.update(tensor.numpy().tobytes())
    require(digest.hexdigest() == result["normalizer_sha256"],"Saved normalizer state differs from evaluation receipt")
    frozen = Path(json.loads((run/"preparation.json").read_text())["source_root"])
    frozen_checks = {name:sha(frozen/name) == expected for name,expected
                     in cfg["training_state"]["protocol"]["implementation_files"].items()}
    frozen_integrity(frozen_checks)
    author_path = root/"audit/author_combination_reference_seed2_v1_20261001/summary.json"
    author = json.loads(author_path.read_text())
    checkpoint = Path(result["checkpoint"])
    return {"run":str(run),"selection_path":str(run/"selection.json"),"selection_sha256":sha(run/"selection.json"),
        "train_uids":selection["train_episode_uids"],"validation_uids":selection["validation_episode_uids"],
        "resolved_config_sha256":sha(run/"resolved_config.yaml"),
        "rank_progress":[{key:p[key] for key in ("status","formal_epochs","completed_epochs","world_size")} for p in progress],
        "normalizer":{"path":str(normalizer_path),"bytes":normalizer_path.stat().st_size,"sha256":sha(normalizer_path),
                      "state_sha256":digest.hexdigest(),
                      "state_shapes":{key:list(value.shape) for key,value in state.items()},
                      "train_only_provenance":"CanonicalLiberoDataset.get_normalizer + frozen exact R1 UID selection"},
        "frozen_source_file_checks":frozen_checks,"checkpoint_path":str(checkpoint),
        "checkpoint_current_exists":checkpoint.is_file(),"checkpoint_current_bytes":checkpoint.stat().st_size,
        "checkpoint_sha256_historical":result["checkpoint_sha256"],"fresh_checkpoint_read":False,
        "R1":{"receipt":str(result_path),"sha256":sha(result_path),"status":result["status"],
              "successes_recounted":int(sum(scores)),"episodes_recounted":len(scores),"selected_epoch":result["selected_epoch_zero_based"],
              "seed":result["seed"],"runner_settings":result["runner_settings"]},
        "R0":{"receipt":str(author_path),"sha256":sha(author_path),"status":author["status"],
              "successes_recorded":sum(task["successes"] for task in author["tasks"]),
              "episodes_recorded":sum(task["trials"] for task in author["tasks"])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--bpp-root",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--hf-inventory",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        class ContractTests(unittest.TestCase):
            def test_exact_and_counterexamples(self):
                arrays = dict(obs_source_index=np.arange(3,dtype=np.int64),
                    act_source_index=np.arange(1,4,dtype=np.int64),history_end_index=np.arange(3,dtype=np.int64),
                    action_has_stored_pre_obs=np.array([False,True,True,True]),
                    terminal_obs_source_index=np.array(3,dtype=np.int64))
                verify_indices(arrays,4)
                for key in ("obs_source_index","act_source_index","history_end_index"):
                    with self.subTest(key=key):
                        changed = dict(arrays);changed[key]=arrays[key]+1
                        with self.assertRaises(ValueError):verify_indices(changed,4)
                with self.assertRaises(ValueError):verify_indices(arrays,5)
            def test_source_drift_and_partial_UID_error_ledger(self):
                frozen_integrity({"a":True})
                for checks in ({},{"a":False},{"a":True,"b":False}):
                    with self.assertRaises(ValueError):frozen_integrity(checks)
                report = {"errors":[{"task_uid":"failed-source","error":"bad schema"}]}
                add_uid_issue(report,{"a"},set(),{"a","b"},{"v"})
                self.assertFalse(report["baseline_same_train_validation_uids_verified"])
                self.assertEqual(len(report["errors"]),2)
                encoded = json.dumps(report)
                self.assertIn("failed-source",encoded)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
        require(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(),"Diagnostic self-test failed")
        return
    require(all(value is not None for value in (args.root,args.bpp_root,args.out,args.hf_inventory)),
            "Explicit audit and pinned HF metadata-inventory paths required")
    args.out.mkdir(parents=True,exist_ok=False)
    plan_path = args.root/"audit/libero_formal_data_plan_200gb_20260930.json"
    plan = json.loads(plan_path.read_text())
    items = [item for item in plan["files"] if item["suite"] == "combination"]
    require(len({item["task_uid"] for item in items}) == len(items),"Duplicate Combination task UID")
    bases = {"train":args.root/"audit/source_protocol_snapshot_20261001_v1",
             "test":args.root/"audit/eval_time_contract_20261001_v1"}
    bundles = {role:load_bundle(base) for role,base in bases.items()}
    report = {"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"Combination only; metadata and non-RGB numeric arrays",
              "tool_sha256":sha(__file__),"plan_path":str(plan_path),"plan_sha256":sha(plan_path),
              "bpp_commit":subprocess.check_output(["git","-C",str(args.bpp_root),"rev-parse","HEAD"],text=True).strip(),
              "clock_bundles":{role:bundle[2] for role,bundle in bundles.items()},"files":[],"errors":[]}
    native = args.bpp_root/"behavior_prompting/train_network"
    published = json.loads(args.hf_inventory.read_text())
    require(published["metadata_only"] is True and published["repo"] == "austinpatel/libero_gen_spatial_combination_hdf5"
            and {published["requested_revision"],published["resolved_revision"]} == {item["revision"] for item in items},
            "HF metadata inventory is not the exact pinned Combination revision")
    published_files = {item["path"]:item for item in published["files"]}
    require(len(published_files) == len(published["files"]),"Duplicate published path")
    for item in items:
        source = published_files[item["path"]]
        require(source["size"] == item["source_bytes"] and source["lfs_sha256"] == item["source_sha256"],
                "Current pinned HF metadata and acquisition plan differ")
    report["published_inventory"] = {"path":str(args.hf_inventory),"sha256":sha(args.hf_inventory),
                                     "api":published["api"],"revision":published["resolved_revision"]}
    metadata = {}
    for role,directory in (("train","libero_spatial_selected_combinations_inverse_view"),
                           ("test","libero_spatial_selected_combinations_view")):
        path = native/"env/libero/bddl_files"/directory/"task_metadata.yaml"
        tasks = yaml.safe_load(path.read_text())["tasks"]
        expected = {Path(item["path"]).name.removesuffix("_demo.hdf5") for item in items if item["split"] == role}
        require(expected <= set(tasks),"Planned Combination tasks missing from official native definitions")
        upstream = {Path(name).name.removesuffix("_demo.hdf5") for name in published_files
                    if "/"+directory+"/" in name and name.endswith(".hdf5")}
        metadata[role] = {"path":str(path),"sha256":sha(path),"tasks":len(tasks),
                          "planned_tasks":len(expected),"upstream_published_tasks":len(upstream),
                          "native_defined_outside_plan":sorted(set(tasks)-expected),
                          "native_defined_not_published":sorted(set(tasks)-upstream),
                          "published_outside_plan":sorted(upstream-expected),
                          "execution_step_counts":dict(Counter(len(tasks[name].get("execution_steps",[])) for name in expected))}
    report["official_task_metadata"] = metadata
    import torch
    initial_states = []
    for item in items:
        if item["split"] != "test":continue
        name = Path(item["path"]).name.removesuffix("_demo.hdf5")
        directory = Path(item["path"]).parent.name
        bddl = native/"env/libero/bddl_files"/directory/(name+".bddl")
        initial = native/"env/libero/init_files"/directory/(name+".pruned_init")
        states = torch.load(initial,map_location="cpu",weights_only=False)
        require(len(states) >= 50 and np.isfinite(np.asarray(states)).all(),"TEST native initial states incomplete/nonfinite")
        initial_states.append({"task_uid":item["task_uid"],"bddl_path":str(bddl),"bddl_sha256":sha(bddl),
                               "init_path":str(initial),"init_sha256":sha(initial),
                               "initial_state_shape":list(np.asarray(states).shape)})
    report["native_test_initial_states"] = initial_states
    report["official_config_sha256"] = {str(path):sha(path) for path in (
        native/"config/task/liberogen_spatial_combination.yaml",native/"config/task/libero_defaults.yaml",
        native/"config/modifiers/libero/liberogen_spatial_combination.yaml")}
    for index,item in enumerate(items):
        clocks,evidence,_ = bundles[item["split"]]
        try:
            report["files"].append(audit_file(item,args.root/"data/canonical",bases[item["split"]],clocks,evidence))
        except (OSError,KeyError,ValueError) as error:
            report["errors"].append({"task_uid":item["task_uid"],"error":type(error).__name__+": "+str(error)})
        if (index+1)%20 == 0:print(json.dumps({"files_inspected":index+1,"errors":len(report["errors"])}),flush=True)
    episodes = [episode for file in report["files"] for episode in file["episodes"]]
    report["coverage"] = {role:{"episodes":sum(e["role"] == role for e in episodes),
        "raw_frames":sum(e["length"] for e in episodes if e["role"] == role),
        "causal_queries":sum(e["causal_query_count"] for e in episodes if e["role"] == role)} for role in ("train","val","test")}
    report["planned_tasks"] = dict(Counter(item["split"] for item in items))
    report["verified_tasks"] = dict(Counter(file["split"] for file in report["files"]))
    report["source_original_files_currently_present"] = sum(file["source_original_currently_exists"] for file in report["files"])
    report["absolute_action_field"] = {role:{"present":sum(e["role"] == role and e["abs_actions_present"] for e in episodes),
        "absent":sum(e["role"] == role and not e["abs_actions_present"] for e in episodes)} for role in ("train","val","test")}
    actual_train = {e["uid"] for e in episodes if e["role"] == "train"}
    actual_val = {e["uid"] for e in episodes if e["role"] == "val"}
    try:
        report["baseline"] = audit_baseline(args.root,{item["task_uid"] for item in items if item["split"] == "train"},
                                            {item["task_uid"] for item in items if item["split"] == "test"})
        add_uid_issue(report,actual_train,actual_val,set(report["baseline"].pop("train_uids")),
                      set(report["baseline"].pop("validation_uids")))
    except (OSError,KeyError,ValueError) as error:
        report["errors"].append({"scope":"baseline","error":type(error).__name__+": "+str(error)})
        report["baseline_same_train_validation_uids_verified"] = False
    report["status"] = "failed_readonly_audit" if report["errors"] else "completed_readonly_audit"
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (args.out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="ascii")
    compact = {key:value for key,value in report.items() if key != "files"}
    compact["audit_path"] = str(args.out/"audit.json")
    compact["audit_sha256"] = sha(args.out/"audit.json")
    (args.out/"summary.json").write_text(json.dumps(compact,indent=2,allow_nan=False)+"\n",encoding="ascii")
    from matplotlib import pyplot as plt
    labels = ["Native-defined TRAIN tasks","Published/planned TRAIN tasks","TRAIN demos","VAL demos", "TEST tasks","TEST demos","Clock-verified UIDs"]
    train_count = report["planned_tasks"]["train"]
    test_count = report["planned_tasks"]["test"]
    expected = [metadata["train"]["tasks"],metadata["train"]["upstream_published_tasks"],
                train_count*20,train_count*5,test_count,test_count*50,train_count*25+test_count*50]
    actual = [report["verified_tasks"].get("train",0),report["coverage"]["train"]["episodes"],
              report["coverage"]["val"]["episodes"],report["verified_tasks"].get("test",0),
              report["coverage"]["test"]["episodes"],len(episodes)]
    actual.insert(1,report["verified_tasks"].get("train",0))
    fig,axis = plt.subplots(figsize=(8,4),layout="constrained")
    axis.barh(labels,np.asarray(actual)/np.asarray(expected),color="teal")
    for index,(count,total) in enumerate(zip(actual,expected)):axis.text(.02,index,f"{count} / {total}",va="center",color="white")
    axis.set_xlim(0,1);axis.set_xlabel("Verified metadata/numeric-clock coverage")
    axis.set_title("LIBERO-Gen Combination readiness\nRGB clocks remain source-protocol assumptions; no semantic labels")
    fig.savefig(args.out/"coverage.png",dpi=150);plt.close(fig)
    print(json.dumps({"out":str(args.out),"errors":report["errors"],"coverage":report["coverage"]},indent=2))


if __name__ == "__main__":
    main()
