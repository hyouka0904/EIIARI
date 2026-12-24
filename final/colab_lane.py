"""Prepare a small Colab source bundle and import Final session ZIPs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def bundle(destination):
    repo = Path(__file__).resolve().parents[1]
    modules = {
        'final': 'colab_lane train_lane lane_dataset lane_augment lane_guard',
        'project6/yolo11n': 'road utils/lane_mask utils/yolo_classes',
        'project7/team/road_following': 'model deploy candidate_factory spatial_model',
    }
    with ZipFile(str(destination), 'w') as archive:
        for folder, names in modules.items():
            for name in names.split():
                path = folder + '/' + name + '.py'
                archive.write(str(repo / path), path)


def prepare(source, destination):
    """Keep each archive separate so repeated filenames never overwrite labels."""
    from .lane_dataset import split
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=str(destination.parent)) as tmp:
        root = Path(tmp) / 'lane'
        for part in ('train', 'val'):
            archives = sorted((Path(source) / part).glob('*.zip'))
            if not archives:
                raise ValueError('找不到場次 ZIP ' + str(Path(source) / part))
            for i, path in enumerate(archives):
                with ZipFile(str(path)) as archive:
                    names = set(archive.namelist())
                    if len(names) != len(archive.infolist()):
                        raise ValueError('ZIP 內有重複檔名 ' + str(path))
                    for name in names:
                        item = Path(name)
                        if item.is_absolute() or '..' in item.parts:
                            raise ValueError(name)
                        if item.suffix == '.jpg' and str(item.with_suffix('.json')) not in names:
                            raise ValueError('缺少照片紀錄 ' + name)
                        if item.suffix in ('.jpg', '.json'):
                            archive.extract(name, str(root / part / str(i)))
        rows = split(root)
        for part, group in zip(('train', 'val'), rows):
            total = sum(1 for _ in (root / part).rglob('*.jpg'))
            print(part, len(group), '循線照片，略過未標點', total - len(group))
        root.rename(destination)
    return destination


if __name__ == '__main__':
    bundle(Path(__file__).with_name('lane_code.zip'))
