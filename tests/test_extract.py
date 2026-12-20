import numpy as np
import torch

from memtok.features.extract import SIDE, encode_frames
from tests.fakes import CharTokenizer


def test_encode_frames_shape_tiny_vision():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2VLImageProcessor

    cfg = Qwen2_5_VLConfig(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                           num_attention_heads=4, num_key_value_heads=2,
                           rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]},
                           vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
                                          "out_hidden_size": 64, "fullatt_block_indexes": [1]})
    visual = Qwen2_5_VLForConditionalGeneration(cfg).visual.to(torch.bfloat16).eval()
    improc = Qwen2VLImageProcessor(min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
    frames = np.random.randint(0, 255, (3, 180, 320, 3), dtype=np.uint8)
    out = encode_frames(visual, improc, frames, "cpu")
    assert out.shape == (3, 64, 64)
    # frames are independent: encoding one frame alone gives the same tokens
    one = encode_frames(visual, improc, frames[1:2], "cpu")
    assert torch.allclose(out[1].float(), one[0].float(), atol=2e-2)
