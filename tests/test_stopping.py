from drr_pipeline.stopping import should_stop


def test_should_stop():
    assert not should_stop(5, 3, None) and not should_stop(5, 3, 0)               # tắt
    assert not should_stop(5, 3, 3) and should_stop(6, 3, 3)                      # đúng sau 3 epoch không cải thiện
    assert not should_stop(6, 3, 3, min_epoch=20) and should_stop(20, 3, 3, min_epoch=20)   # khởi động của a1
    assert not should_stop(0, -1, 5)                                              # chưa có epoch nào cải thiện: không dừng ở epoch 0
