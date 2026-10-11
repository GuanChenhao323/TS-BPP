"""Stage bookkeeping: P1/P3 eligibility and next-unsatisfied-stage replanning."""
from ksp.datagen.predicates import (effective_satisfaction, eligible_p1_grasps, eligible_p3_places,
                                    next_unsatisfied_stage, parse_stage, scripted_move_stages)

CHAIN = ["Touch plate_1", "Place plate_1 main_table_stove_front_region",
         "Grasp akita_black_bowl_1", "Place akita_black_bowl_1 plate_1"]
COMBO_PREFIX = ["Grasp akita_black_bowl_1", "Place akita_black_bowl_1 plate_1"]
TWO = ["Grasp bowl_1", "Place bowl_1 plate_1", "Grasp cream_cheese_1", "Place cream_cheese_1 bowl_1"]


def test_parse_stage_lowercases():
    assert parse_stage("Place Bowl_1 Plate_1") == ("place", ("bowl_1", "plate_1"))


def test_eligibility_respects_prefix():
    # chain with a 2-stage replayed prefix: only the scripted grasp/place qualify
    assert eligible_p1_grasps(CHAIN, n_prefix=2) == [(2, "akita_black_bowl_1")]
    assert eligible_p3_places(CHAIN, n_prefix=2) == [(3, "akita_black_bowl_1")]
    # combination with replayed grasp, scripted place: P1 eligible (slip after replayed close)
    assert eligible_p1_grasps(COMBO_PREFIX, n_prefix=1) == [(0, "akita_black_bowl_1")]
    assert eligible_p3_places(COMBO_PREFIX, n_prefix=1) == [(1, "akita_black_bowl_1")]
    # both replayed -> nothing eligible
    assert eligible_p1_grasps(COMBO_PREFIX, n_prefix=2) == []
    assert eligible_p3_places(COMBO_PREFIX, n_prefix=2) == []
    assert eligible_p1_grasps(TWO, 0) == [(0, "bowl_1"), (2, "cream_cheese_1")]
    assert scripted_move_stages(CHAIN, 2) == [2, 3]


def test_next_unsatisfied_progress():
    sat = [None, False, None, False]
    assert next_unsatisfied_stage(CHAIN, sat, {"akita_black_bowl_1": False}) == 0
    sat = [None, True, None, False]  # plate placed -> touch implied
    assert next_unsatisfied_stage(CHAIN, sat, {"akita_black_bowl_1": False}) == 2
    assert next_unsatisfied_stage(CHAIN, sat, {"akita_black_bowl_1": True}) == 3
    sat = [None, True, None, True]
    assert next_unsatisfied_stage(CHAIN, sat, {"akita_black_bowl_1": False}) == 4


def test_next_unsatisfied_after_slip_and_drop():
    # P1/P3 on the second object: first pair done, second object not held -> regrasp stage 2
    sat = [None, True, None, False]
    assert next_unsatisfied_stage(TWO, sat, {"bowl_1": False, "cream_cheese_1": False}) == 2
    # regression: first place undone (bowl knocked off) -> earliest broken stage
    sat = [None, False, None, True]
    assert next_unsatisfied_stage(TWO, sat, {"bowl_1": False, "cream_cheese_1": False}) == 0


def test_kind_ineligibility():
    from ksp.datagen.constants import KIND_B2, KIND_EC_P1, KIND_EC_P3
    from ksp.datagen.predicates import kind_ineligibility
    existing = ["Open wooden_cabinet_1_top_region", "Grasp akita_black_bowl_1",
                "Place akita_black_bowl_1 wooden_cabinet_1_top_region"]
    assert kind_ineligibility(existing, 0, KIND_B2).startswith("scripted_unsupported_stage:Open")
    assert kind_ineligibility(existing, 1, KIND_EC_P1) is None          # Open replayed -> fine
    assert kind_ineligibility(["Turnon flat_stove_1"], 0, KIND_EC_P3).startswith("scripted_unsupported")
    assert kind_ineligibility(COMBO_PREFIX, 2, KIND_EC_P1) == "no_eligible_p1_grasp"
    assert kind_ineligibility(COMBO_PREFIX, 2, KIND_B2) == "no_scripted_move_stage"
    assert kind_ineligibility(COMBO_PREFIX, 1, KIND_EC_P3) is None
    assert kind_ineligibility(COMBO_PREFIX, 1, KIND_EC_P3, ["Grasp akita_black_bowl_1"]) == "no_eligible_p3_place"


def test_effective_satisfaction_shapes():
    done = effective_satisfaction(TWO, [None, True, None, False], {"bowl_1": False, "cream_cheese_1": True})
    assert done == [True, True, True, False]
    try:
        effective_satisfaction(TWO, [None], {})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
