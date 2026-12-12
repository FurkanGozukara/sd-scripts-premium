from library.train_util import split_train_val


def test_split_train_val():
    paths = ["path1", "path2", "path3", "path4", "path5", "path6", "path7"]
    sizes = [(1, 1), (2, 2), None, (4, 4), (5, 5), (6, 6), None]
    result_paths, result_sizes = split_train_val(paths, sizes, True, 0.2, 1234)
    assert result_paths == ["path2", "path3", "path6", "path5", "path1", "path4"], result_paths
    assert result_sizes == [(2, 2), None, (6, 6), (5, 5), (1, 1), (4, 4)], result_sizes

    result_paths, result_sizes = split_train_val(paths, sizes, False, 0.2, 1234)
    assert result_paths == ["path7"], result_paths
    assert result_sizes == [None], result_sizes


if __name__ == "__main__":
    test_split_train_val()


def test_validation_datasets_keep_their_captions(tmp_path, monkeypatch):
    """Validation subsets train with every caption (kohya-ss/sd-scripts #2514): caption dropout made validation loss
    noisy and not comparable between runs."""
    import argparse

    from PIL import Image

    from library import config_util, train_util

    folder = tmp_path / "1_ohwx"
    folder.mkdir()
    for index in range(10):
        Image.new("RGB", (64, 64), (index * 20, 0, 0)).save(folder / f"{index}.png")
        (folder / f"{index}.txt").write_text("ohwx man, red", encoding="utf-8")
    user_config = {
        "general": {"resolution": 64, "caption_extension": ".txt", "validation_split": 0.2, "validation_seed": 1},
        "datasets": [{"subsets": [{"image_dir": str(folder), "class_tokens": "ohwx", "num_repeats": 1, "caption_dropout_rate": 0.5,
                                   "caption_tag_dropout_rate": 0.3, "caption_dropout_every_n_epochs": 2}]}],
    }
    blueprint = config_util.BlueprintGenerator(config_util.ConfigSanitizer(True, True, False, True)).generate(
        user_config, argparse.Namespace(), tokenizer=None
    )
    train_group, val_group = config_util.generate_dataset_group_by_blueprint(blueprint.dataset_group)
    train_subset = train_group.datasets[0].subsets[0]
    val_subset = val_group.datasets[0].subsets[0]
    assert (train_subset.caption_dropout_rate, train_subset.caption_tag_dropout_rate, train_subset.caption_dropout_every_n_epochs) == (0.5, 0.3, 2)
    assert (val_subset.caption_dropout_rate, val_subset.caption_tag_dropout_rate, val_subset.caption_dropout_every_n_epochs) == (0.0, 0.0, 0)
