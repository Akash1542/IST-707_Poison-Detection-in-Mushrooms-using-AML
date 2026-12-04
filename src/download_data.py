from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from src.config import DATA_FILE

URL = 'https://archive.ics.uci.edu/static/public/73/mushroom.zip'


def main():
    if DATA_FILE.exists():
        print(f'Already present: {DATA_FILE}')
        return
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(URL, timeout=45) as response:
            archive = ZipFile(BytesIO(response.read()))
        with archive:
            name = next(n for n in archive.namelist()
                        if n.rsplit('/', 1)[-1] == DATA_FILE.name)
            content = archive.read(name)
        DATA_FILE.write_bytes(content)
    except Exception as exc:
        raise SystemExit(
            f'Download failed: {exc}\nDownload {URL} in your browser, '
            f'extract agaricus-lepiota.data, and place it at {DATA_FILE}'
        ) from exc
    print(f'Dataset saved: {DATA_FILE}')


if __name__ == '__main__':
    main()
