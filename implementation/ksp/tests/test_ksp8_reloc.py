"""v8 re-localisation source (§K.5a): pending effect key round(j) -> event chunk -> oracle stage."""
import numpy as np

from ksp.eval.analysis import ksp8_pending_series


def test_pending_key_maps_to_event_chunk_and_done():
    meta = dict(ksp7_prompt=dict(effect=dict(event_steps=[45, 130, 210, 300])),
                transform=dict(source_chunks=list(range(16))))
    arrays = dict(ksp8_progress=np.array([0.1, 0.9, 2.2, 3.4, 3.6]), ksp8_t=np.arange(5) * 20)
    chunks, done = ksp8_pending_series(meta, arrays)
    assert chunks.shape == (5, 16)
    assert chunks[0].argmax() == 45 // 20 and chunks[1].argmax() == 130 // 20 and chunks[2].argmax() == 210 // 20
    assert chunks[3].argmax() == 300 // 20 and done.tolist() == [0, 0, 0, 0, 1] and chunks[4].sum() == 0
    assert ksp8_pending_series(dict(), arrays) is None
