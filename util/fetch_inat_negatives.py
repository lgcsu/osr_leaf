#!/usr/bin/env python3
"""Download openly licensed iNaturalist photos to use as "not one of our plants" test images.

    data/negatives/inat/<tag>/<photo id>.jpg
    data/negatives/inat/attribution.csv         one row per photo: species, license, credit line, observation link
    data/negatives/inat/ATTRIBUTION.md          the same as a readable credits list
    data/cache/inat_attribution.csv             a copy that scripts/fetch_helena.sh brings back to the laptop

Every photo on disk has a row: the row is written the moment a photo is saved, rows from earlier runs are
kept, and the run ends by checking the folder against the table. The notebooks read the table, so a photo
without a row is never used.

Which species: util/inat_species.csv (tag, taxon, kind). kind = "same" for a species we have enrolled
(a stranger of the same species: the hard case), "other" for one we do not.

Filters: plants only, research-grade observations, photo license CC0 or CC-BY. One photo per
observation, at most --per-observer per person, --per-species per species.

When and where: the narrowest window first, widened only for species that come up short:
    1. --months (October, November), Colorado
    2. --wider-months (September to November), Colorado
    3. --wider-months, temperate North America (so the season still matches)
A species can have its own window instead: add columns `months` ("8 9 10 11") and `box` (Colorado /
temperate North America / anywhere) to its row in the species file. Each photo's row records the window
it came from.

    util/fetch_inat_negatives.py -n            ask the API and count, download nothing
    util/fetch_inat_negatives.py               download (skips photos already on disk)
    util/fetch_inat_negatives.py --per-species 30 --no-widen

Talks to api.inaturalist.org (one request a second) and the iNaturalist open-data photo bucket.
UNVERIFIED: the API parameter and field names are from memory; the script prints each request and the
number of matches, so a wrong name shows up as zero or absurd counts.
"""
import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.inaturalist.org/v1/observations"
AGENT = {"User-Agent": "leaf-negatives-fetch/1.0 (coursework script)"}
# Search areas. "temperate North America" keeps the seasons aligned with ours: no southern-hemisphere spring.
BOXES = {
    "Colorado": {"swlat": 36.99, "swlng": -109.06, "nelat": 41.01, "nelng": -102.04},
    "temperate North America": {"swlat": 30.0, "swlng": -130.0, "nelat": 55.0, "nelng": -60.0},
    "anywhere": {},
}
LICENSES = "cc0,cc-by"
LICENSE_URLS = {"cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
                "cc-by": "https://creativecommons.org/licenses/by/4.0/"}
FIELDS = ["file", "tag", "kind", "taxon", "taxon_id", "observed_on", "place", "window", "observer", "observer_name", "license",
          "license_url", "attribution", "observation", "photo_id", "photo_page", "photo_url", "retrieved"]


def read_table(path):
    # -> {file: row} from an earlier run; empty if there is none
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def write_table(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table[file] for file in sorted(table))
    tmp.replace(path)


def write_credits(path, table):
    lines = ["# iNaturalist photo credits", "",
             "Photos from iNaturalist (https://www.inaturalist.org), used as test images only. "
             "Each is used under the license shown; no changes other than resizing.", ""]
    for file in sorted(table):
        row = table[file]
        lines.append(f"- `{file}`: *{row['taxon']}*, {row['attribution']}. License: {row['license_url']}. "
                     f"Observation: {row['observation']}. Retrieved {row['retrieved']}.")
    path.write_text("\n".join(lines) + "\n")


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as response:
        return json.load(response)


def download(url, dest):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as response:
        data = response.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def window_label(months, box_name):
    return f"months {'-'.join(map(str, months))}, {box_name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--species", type=Path, default=ROOT / "util" / "inat_species.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "negatives" / "inat")
    parser.add_argument("--per-species", type=int, default=20, help="most photos to hold per species, earlier runs included")
    parser.add_argument("--per-observer", type=int, default=2, help="photos per person per species")
    parser.add_argument("--max-total", type=int, default=600, help="most photos to hold over all species, earlier runs included")
    parser.add_argument("--months", type=int, nargs="+", default=[10, 11])
    parser.add_argument("--wider-months", type=int, nargs="+", default=[9, 10, 11],
                        help="months tried when the first window comes up short")
    parser.add_argument("--no-widen", action="store_true", help="first window only, even if a species comes up short")
    parser.add_argument("--size", default="large", choices=["medium", "large", "original"],
                        help="large = longest side up to 1024 px")
    parser.add_argument("-n", "--dry-run", action="store_true", help="count matches, download nothing")
    args = parser.parse_args()

    # Tried in order until a species has --per-species photos. Each photo's row records its window.
    windows = [(args.months, "Colorado")]
    if not args.no_widen:
        windows += [(args.wider_months, "Colorado"), (args.wider_months, "temperate North America")]
    windows = list(dict.fromkeys((tuple(months), box) for months, box in windows))

    with open(args.species, newline="") as f:
        species = list(csv.DictReader(f))
    print(f"[1/3] {len(species)} species from {args.species}; licenses {LICENSES}; up to {args.per_species} each")
    print(f"      caps, counting photos from earlier runs: {args.per_species} per species, {args.per_observer} per observer "
          f"per species, {args.max_total} in total")
    print("      windows, in order: " + "  ->  ".join(window_label(*w) for w in windows))
    print("      a species row may set its own: columns months (e.g. \"8 9 10 11\") and box (" + " / ".join(BOXES) + ")")

    table_path = args.out / "attribution.csv"
    table = read_table(table_path)
    print(f"      attribution table: {len(table)} rows from earlier runs ({table_path})")
    over = {tag: n for tag, n in Counter(row["tag"] for row in table.values()).items() if n > args.per_species}
    if over:
        print("      already over the per-species cap (nothing is deleted): " + ", ".join(f"{tag} {n}" for tag, n in over.items()))
    rows, count, short = [], Counter(), {}
    total = lambda: len(table) + (len(rows) if args.dry_run else 0)      # photos held, over all runs
    for number, entry in enumerate(species, start=1):
        tag, taxon, kind = entry["tag"], entry["taxon"], entry["kind"]
        # The caps count what is already on disk, so a second run tops a species up instead of adding 20 more
        held = [row for row in table.values() if row["tag"] == tag and (ROOT / "data" / row["file"]).exists()]
        if len(held) >= args.per_species:
            print(f"[2/3] ({number}/{len(species)}) {tag}: have {len(held)} of {args.per_species} already, skipped (no request sent)")
            count["species skipped: already full"] += 1
            continue
        if total() >= args.max_total:
            print(f"[2/3] ({number}/{len(species)}) {tag}: skipped, --max-total {args.max_total} reached")
            count["species skipped: total cap reached"] += 1
            continue
        own = [(tuple(int(m) for m in entry["months"].split()) if entry.get("months") else windows[0][0],
                entry.get("box") or windows[0][1])] if entry.get("months") or entry.get("box") else []
        print(f"[2/3] ({number}/{len(species)}) {tag} = {taxon} ({kind})" + ("  [own window from the species file]" if own else ""))

        per_observer, seen, taken = Counter(row["observer"] for row in held), set(), len(held)
        held_photos = {str(row["photo_id"]) for row in held}
        print(f"      on disk already: {len(held)}; looking for {args.per_species - len(held)} more")
        for months, box_name in own or windows:
            if taken >= args.per_species or total() >= args.max_total:
                break
            label = window_label(months, box_name)
            params = {"taxon_name": taxon, "iconic_taxa": "Plantae", "quality_grade": "research", "photos": "true",
                      "photo_license": LICENSES, "month": ",".join(map(str, months)),
                      "per_page": 200, "order_by": "id", "order": "desc", **BOXES[box_name]}
            url = f"{API}?{urllib.parse.urlencode(params)}"
            print(f"      window: {label}\n      GET {url}")
            try:
                found = get_json(url)
            except Exception as error:                  # one request failing should not lose the others
                print(f"      request failed: {error}")
                count["request failed"] += 1
                continue
            time.sleep(1)
            results = found.get("results", [])
            print(f"      {found.get('total_results')} observations match, {len(results)} on this page")

            from_window = 0
            for observation in results:
                if taken >= args.per_species or total() >= args.max_total:
                    break
                if observation.get("id") in seen:
                    continue                            # already taken from a narrower window
                if any(str(p.get("id")) in held_photos for p in observation.get("photos", [])):
                    continue                            # already on disk from an earlier run, and already counted
                photos = [p for p in observation.get("photos", []) if p.get("license_code") in LICENSES.split(",")]
                observer = (observation.get("user") or {}).get("login", "")
                if not photos or per_observer[observer] >= args.per_observer:
                    count["observation skipped: no open photo, or observer's share used"] += 1
                    continue
                photo = photos[0]
                photo_url = photo["url"].replace("/square.", f"/{args.size}.")
                dest = args.out / tag / f"{photo['id']}{Path(urllib.parse.urlparse(photo_url).path).suffix or '.jpg'}"
                license_code = photo.get("license_code", "")
                row = {"file": str(dest.relative_to(ROOT / "data")), "tag": tag, "kind": kind,
                       "taxon": (observation.get("taxon") or {}).get("name", taxon),
                       "taxon_id": (observation.get("taxon") or {}).get("id", ""),
                       "observed_on": observation.get("observed_on", ""), "place": observation.get("place_guess", ""),
                       "window": label,
                       "observer": observer, "observer_name": (observation.get("user") or {}).get("name", ""),
                       "license": license_code, "license_url": LICENSE_URLS.get(license_code, ""),
                       "attribution": photo.get("attribution", ""),
                       "observation": f"https://www.inaturalist.org/observations/{observation.get('id')}",
                       "photo_id": photo["id"], "photo_page": f"https://www.inaturalist.org/photos/{photo['id']}",
                       "photo_url": photo_url, "retrieved": time.strftime("%Y-%m-%d")}
                if not row["attribution"]:
                    count["photo skipped: no credit line from the API"] += 1
                    print(f"      skip  photo {photo['id']}: the API gave no attribution text")
                    continue
                if args.dry_run:
                    print(f"      would get {photo_url}  ({license_code}; {row['attribution']}; {row['observed_on']})")
                elif dest.exists():
                    count["photo already on disk"] += 1
                    earlier = table.get(row["file"], row)
                    row["retrieved"], row["window"] = earlier["retrieved"], earlier.get("window") or label
                    print(f"      have  {dest.relative_to(ROOT)}")
                else:
                    try:
                        size = download(photo_url, dest)
                    except Exception as error:
                        print(f"      download failed {photo_url}: {error}")
                        count["download failed"] += 1
                        continue
                    time.sleep(0.5)
                    count["photo downloaded"] += 1
                    print(f"      saved {dest.relative_to(ROOT)}  {size / 1e3:.0f} kB  ({row['attribution']})")
                if not args.dry_run:
                    table[row["file"]] = row
                    write_table(table_path, table)      # at once: a crash never leaves a photo without its row
                seen.add(observation.get("id"))
                per_observer[observer] += 1
                taken += 1
                from_window += 1
                rows.append(row)
            count[f"photos from window: {label}"] += from_window
            print(f"      {from_window} taken from this window, {taken} of {args.per_species} so far")
        count[f"photos, {kind} species"] += taken
        if taken < args.per_species:
            short[tag] = taken
            print(f"      still short: {taken} of {args.per_species}. Give {tag} its own months / box in {args.species.name}")

    unattributed = []
    if args.dry_run:
        print(f"[3/3] dry run: nothing written")
    else:
        on_disk = {str(path.relative_to(ROOT / "data")) for path in args.out.rglob("*")
                   if path.suffix.lower() in (".jpg", ".jpeg", ".png")}
        unattributed = sorted(on_disk - set(table))
        gone = sorted(set(table) - on_disk)
        for file in gone:
            print(f"      row dropped, its photo is no longer on disk: {file}")
            del table[file]
        write_table(table_path, table)
        write_credits(args.out / "ATTRIBUTION.md", table)
        write_table(ROOT / "data" / "cache" / "inat_attribution.csv", table)
        print(f"[3/3] wrote {table_path}, ATTRIBUTION.md and data/cache/inat_attribution.csv: {len(table)} photos "
              f"({len(rows)} new or re-listed this run, {len(gone)} rows dropped)")
        for file in unattributed:
            print(f"      NO ATTRIBUTION ROW for {file}: delete it, it must not be used")

    print("\nSummary")
    print(f"  species in the list {len(species)}, photos added or re-listed this run {len(rows)}, "
          f"photos in the attribution table {len(table)}")
    print(f"  photos on disk without a row: {len(unattributed)}" + ("" if not unattributed else "  <-- fix before using"))
    print("  windows: " + ", ".join(f"[{w}] {n}" for w, n in Counter(row.get("window", "") for row in table.values()).items()))
    print("  species still short: " + (", ".join(f"{tag} {n}" for tag, n in short.items()) or "none"))
    print("  licenses: " + ", ".join(f"{code} {n}" for code, n in Counter(row["license"] for row in table.values()).items()))
    for what, n in sorted(count.items()):
        print(f"  {what}: {n}")
    per_tag = Counter(row["tag"] for row in (rows if args.dry_run else table.values()))
    print("  per species: " + ", ".join(f"{tag} {n}" for tag, n in per_tag.items()))


if __name__ == "__main__":
    main()
