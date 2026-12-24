def test_torch_cuda_available():
    import torch

    assert torch.__version__
    assert torch.cuda.is_available()
