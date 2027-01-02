from train import make_data

def test_data_labels_and_size():
    texts, labels = make_data(200)
    assert len(texts) == 200
    assert set(labels) == {0, 1}

def test_text_is_not_empty():
    texts, _ = make_data(20)
    assert all(isinstance(text, str) and text.strip() for text in texts)
