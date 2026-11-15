"""Explicit legacy-to-NAS path aliases; content hashes remain unchanged."""
ALIASES = {'/data/guanchenhao': '/mnt/data/gch/data_guanchenhao',
           '/home/guanchenhao': '/mnt/data/gch/home_guanchenhao'}


def normalize(value):
    if isinstance(value, str):
        for old, new in ALIASES.items():
            value = value.replace(old + '/', new + '/')
            if value == old:
                value = new
        return value
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize(item) for item in value]
    return value
