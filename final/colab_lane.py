"""Prepare a small Colab source bundle and import Final session ZIPs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def bundle(destination):
    repo = Path(__file__).resolve().parents[1]
    modules = {
        'final': 'colab_lane train_lane shuffle lane_dataset lane_augment lane_guard',
        'project6/yolo11n': 'road utils/lane_mask utils/yolo_classes',
        'project7/team/road_following': 'model deploy candidate_factory spatial_model',
    }
    with ZipFile(str(destination), 'w') as archive:
        for folder, names in modules.items():
            for name in names.split():
                path = folder + '/' + name + '.py'
                archive.write(str(repo / path), path)


def _extract(path, target):
    with ZipFile(str(path)) as archive:
        names = set(archive.namelist())
        if len(names) != len(archive.infolist()):
            raise ValueError('ZIP 內有重複檔名 ' + str(path))
        for name in names:
            item = Path(name)
            if not name.endswith('/') and item.as_posix() != name:
                raise ValueError('ZIP 檔名不正確 ' + name)
            if item.suffix == '.json' and item.stem.startswith('xy_') and str(item.with_suffix('.jpg')) not in names:
                raise ValueError('缺少已標點照片 ' + name)
            if item.is_absolute() or '..' in item.parts:
                raise ValueError(name)
            if item.suffix == '.jpg' and str(item.with_suffix('.json')) not in names:
                raise ValueError('缺少照片紀錄 ' + name)
            if item.suffix in ('.jpg', '.json'):
                archive.extract(name, str(target))


def prepare(source, destination):
    """Keep each archive separate so repeated filenames never overwrite labels."""
    from .lane_dataset import split
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(destination.parent)) as tmp:
        root = Path(tmp) / 'lane'
        source = Path(source)
        packages = [source] if source.is_file() else list(source.glob('final-*.zip'))
        if packages:
            package = max(packages, key=lambda path: (path.stat().st_mtime_ns, path.name))
            print('使用整包', package.name, '，洗牌後約 80% 訓練、20% 驗證')
            _extract(package, root)
        else:
            for part in ('train', 'val'):
                archives = sorted((source / part).glob('*.zip'))
                if not archives:
                    raise ValueError('請將 Capture 下載的 final-*.zip 放進 ' + str(source))
                for i, path in enumerate(archives):
                    _extract(path, root / part / str(i))
        rows = split(root)
        total = sum(1 for _ in root.rglob('*.jpg'))
        print('訓練', len(rows[0]), '驗證', len(rows[1]), '略過未標點', total - sum(map(len, rows)))
        root.rename(destination)
    return destination


if __name__ == '__main__':
    bundle(Path(__file__).with_name('lane_code.zip'))
