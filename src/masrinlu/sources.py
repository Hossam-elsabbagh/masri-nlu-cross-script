import json
import re
from collections import Counter
from urllib.parse import urlencode
from urllib.request import urlopen

from masrinlu.data import save_json


SOURCES = {
    "code_switching": "SDAIANCAI/Ar-En-Code-Switching-Textual-Dataset",
    "arabizi": "UBC-NLP/nilechat-arabizi-egy",
}


def viewer(endpoint, **parameters):
    url = f"https://datasets-server.huggingface.co/{endpoint}?{urlencode(parameters)}"
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def inspect_sources(destination):
    from huggingface_hub import HfApi

    manifest = {}
    for kind, repo in SOURCES.items():
        result = {
            "repository": repo,
            "url": f"https://huggingface.co/datasets/{repo}",
            "supervised_nlu": False,
            "sample_count": 0,
        }
        try:
            source = HfApi().dataset_info(repo, timeout=30)
            result.update(
                revision=source.sha,
                files=[item.rfilename for item in source.siblings],
                card_license=source.card_data.license,
            )
            if kind == "code_switching":
                result.update(
                    status="metadata_only",
                    schema={"format": "text"},
                    warning="Card metadata lists CC-BY-SA-4.0. The description imposes"
                    " noncommercial use. Excluded pending clarification.",
                )
            else:
                split = viewer("splits", dataset=repo)["splits"][0]
                payload = viewer("rows", **split, offset=0, length=80)
                rows = [entry["row"] for entry in payload["rows"]]
                counts = Counter(
                    match[0]
                    for row in rows
                    for value in row.values()
                    if isinstance(value, str)
                    for match in re.finditer(
                        r"(?<=[A-Za-z])[2356789](?=[A-Za-z])", value
                    )
                )
                result.update(
                    status="bounded_sample",
                    sample_count=len(rows),
                    schema=payload["features"],
                    embedded_digit_counts=counts,
                    warning="Prefix sample of automatically transliterated noncommercial data."
                    " Text is neither retained nor used as supervised examples.",
                )
        except (OSError, RuntimeError, KeyError, ValueError, IndexError) as error:
            result.update(status="unavailable", warning=str(error))
        manifest[kind] = result
        print(f"{kind}: {result['status']}")
    save_json(destination, manifest)
