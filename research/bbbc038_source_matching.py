"""Recover BBBC038 source project assignments using independent reference-only evidence."""

from collections import Counter, defaultdict
import csv
from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image

from nuclei.data import _atomic_write, _sha256
from nuclei.fresh_data import _csv, _json


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def projects(archives):
    """Read the publisher's original supplementary workbook, retaining source cell values."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(archives / "metadata.xlsx") as wb:
        strings = ["".join(r.itertext()) for r in ET.fromstring(wb.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(wb.read("xl/worksheets/sheet1.xml"))
    output = defaultdict(dict)
    for row in sheet.findall(".//s:row", ns):
        cols = {}
        for cell in row.findall("s:c", ns):
            value = cell.find("s:v", ns)
            if value is not None:
                cols[cell.get("r")[0]] = strings[int(value.text)] if cell.get("t") == "s" else value.text
        stage = {"validation": "stage1", "test": "stage2"}.get(cols.get("C"))
        if stage:
            h, w = map(int, cols["H"].split("x"))
            datum = dict(project=cols["B"], image_group=cols["D"], cell_type=cols["E"], fields=int(cols["F"]),
                         original_res=cols["G"], h=h, w=w, nuclei=int(cols["K"]), avg_object_size=float(cols["L"]),
                         snr=float(cols["I"]), contrast_ratio=float(cols["J"]), stain=cols.get("M", ""))
            output[stage][datum["project"]] = datum
    return output


def read_stats(root):
    stats = read_rows(root / "native_stats.csv")
    for r in stats:
        for k in r:
            if k != "field_id":
                r[k] = float(r[k]) if k in ("avg_object_size", "snr", "contrast_ratio") else int(r[k])
    return stats


def fits(rows, project, dimensions=True):
    n = project["fields"]
    if len(rows) != n or sum(r["nuclei"] for r in rows) != project["nuclei"]:
        return False
    # The spreadsheet reports class-average h/w to whole pixels and other means to six decimals.
    if dimensions and any(abs(np.mean([r[k] for r in rows]) - project[k]) > 1 for k in ("h", "w")):
        return False
    return all(abs(np.mean([r[k] for r in rows]) - project[k]) <= 0.00000051
               for k in ("avg_object_size", "snr", "contrast_ratio"))


def halves(rows):
    """Area, object count and selected-field count for every subset in one half."""
    sums, nuclei, size = np.zeros(1), np.zeros(1, dtype=int), np.zeros(1, dtype=np.int8)
    for r in rows:
        sums = np.concatenate((sums, sums + r["avg_object_size"]))
        nuclei = np.concatenate((nuclei, nuclei + r["nuclei"]))
        size = np.concatenate((size, size+1))
    return sums, nuclei, size


def matching_subsets(pool, project):
    """Enumerate all matching subsets of the supplied pool using area signatures and independent checks."""
    n = project["fields"]
    pool = [r for r in pool if r["nuclei"] <= project["nuclei"] and
            all(r[k] <= n*(project[k]+0.00000051) for k in ("avg_object_size", "snr", "contrast_ratio"))]
    if len(pool) < n:
        return []
    if len(pool) == n:
        return [pool] if fits(pool, project) else []
    if n == 1:
        return [[r] for r in pool if fits([r], project)]
    if len(pool) > 41:
        return []  # Retry after independently confirmed groups have been removed.
    middle = len(pool)//2
    left, right = pool[:middle], pool[middle:]
    a, na, ka = halves(left)
    b, nb, kb = halves(right)
    target = n * project["avg_object_size"]
    tolerance = n*0.00000051
    result = []
    for k in range(max(0,n-len(right)), min(n,len(left))+1):
        ai = np.flatnonzero(ka == k)
        bi = np.flatnonzero(kb == n-k)
        order = np.argsort(b[bi])
        bi = bi[order]
        lo = np.searchsorted(b[bi], target-a[ai]-tolerance)
        hi = np.searchsorted(b[bi], target-a[ai]+tolerance, side="right")
        for j in np.flatnonzero(lo < hi):
            x = ai[j]
            ys = bi[lo[j]:hi[j]]
            for y in ys[nb[ys]+na[x] == project["nuclei"]]:
                chosen = [r for h,r in enumerate(left) if x & (1 << h)]
                chosen += [r for h,r in enumerate(right) if y & (1 << h)]
                if fits(chosen, project):
                    result.append(chosen)
    return result


def bbbc018_matches(root):
    # The DIB instrument stores a 52-byte Cellomics header followed by 512 × 512 little-endian
    # 16-bit pixels. Verify all four 256 × 256 crop positions for every original DNA field.
    def thumbnail(a):
        x = a.reshape(32,8,32,8).mean(axis=(1,3)).ravel()
        return (x-x.mean()) / np.linalg.norm(x-x.mean())

    descriptors, patches, thumbs = [], [], []
    with ZipFile(root / "archives/BBBC018_v1_images.zip") as z:
        for name in sorted(n for n in z.namelist() if n.endswith("-DNA.DIB")):
            data = z.read(name)
            if len(data) != 52 + 512*512*2:
                raise ValueError(f"Unexpected Cellomics field {name}")
            raw = np.frombuffer(data, "<u2", offset=52).reshape(512,512)
            for y in (0,256):
                for x in (0,256):
                    crop = raw[y:y+256, x:x+256]
                    descriptors.append((name,y,x))
                    patches.append(crop)
                    thumbs.append(thumbnail(crop))
    bank = np.array(thumbs)
    result = []
    for f in sorted((root / "images").glob("*.png")):
        with Image.open(f) as im:
            if im.size != (256,256):
                continue
            test = np.asarray(im.convert("L"))
        scores = bank @ thumbnail(test)
        best, second = np.argsort(scores)[-2:][::-1]
        if scores[best] >= .99 and scores[second] < .90:
            native = float(np.corrcoef(patches[best].ravel(), test.ravel())[0,1])
            if native >= .99:
                name, y, x = descriptors[best]
                levels, index = np.unique(patches[best], return_inverse=True)
                lo = np.full(len(levels), 255, dtype=int)
                hi = np.zeros(len(levels), dtype=int)
                np.minimum.at(lo, index.ravel(), test.ravel())
                np.maximum.at(hi, index.ravel(), test.ravel())
                exact_monotone = np.array_equal(lo, hi) and np.all(np.diff(lo) >= 0)
                if not exact_monotone:
                    raise ValueError("Raw and released fluorescence inputs do not share an exact monotone quantization")
                result.append(dict(field_id=f.stem, original_dib=name, crop_y=y, crop_x=x,
                                   native_pixel_correlation=native, thumbnail_correlation=scores[best],
                                   next_best_thumbnail=scores[second], input_intensity_levels=len(levels),
                                   pixels_under_exact_monotone_quantization=test.size))
    if len(result) != 12:
        raise ValueError("Failed to identify all 12 published BBBC018 test crops")
    return result


def recover(stats, catalog, anchors=()):
    assignments = {}
    candidate_sets = {}
    if anchors:
        anchored = {v["field_id"] for v in anchors}
        select = [r for r in stats if r["field_id"] in anchored]
        if not fits(select, catalog["bbbc018"]):
            raise ValueError("Matched raw BBBC018 crops disagree with the publisher's group means")
        assignments.update({r["field_id"]: "bbbc018" for r in select})
        candidate_sets["bbbc018"] = "raw_DNA_crops"
    by_size = sorted(catalog, key=lambda s: (catalog[s]["fields"], s))
    for _ in catalog:
        before = len(assignments)
        for name in by_size:
            if name in candidate_sets:
                continue
            project = catalog[name]
            unclaimed = [r for r in stats if r["field_id"] not in assignments]
            shape = [r for r in unclaimed if max(abs(r[k]-project[k]) for k in ("h", "w")) <= 1]
            for candidates, scope in [(shape, "native_shape_within_one_pixel"), (unclaimed, "all_remaining_fields")]:
                matches = matching_subsets(candidates, project)
                if len(matches) == 1:
                    candidate_sets[name] = scope
                    assignments.update({r["field_id"]: name for r in matches[0]})
                    break
        if len(assignments) == before:
            break
    return assignments, candidate_sets


STAGE2_CROP_PAIRS = (
    ("34f3e3e201d11218d43cfaba4cfdefe37fb8e42bcc0c40aa3775e5ee257ec9e2",
     "9ae3108f955de7535e70b6394bdef7fea58bab3d1a81307b86ef3909de9f7985"),
    ("513b16d3e6f2c41f420349074f17fd096c0c05e63068fa5ca6459fa9ab9a91f0",
     "c617511d068e31a336acb5834423c349aecc967adf7fea04d2485aed5ea61398"),
)


def resolve_exceptions(stage, stats, catalog, matches, scopes):
    """Retain discrepancies against the published aggregate instead of altering any mask."""
    unclaimed = [r for r in stats if r["field_id"] not in matches]
    if stage == "stage1":
        # Both projects have a transposed pair of digits in the published mean crop width.
        for name, total_n in (("CC0_public_domain",219), ("p_14ISBI",418)):
            group = [r for r in unclaimed if (r["nuclei"] == 219) == (total_n == 219)]
            if not fits(group, catalog[name], dimensions=False) or any((r["h"],r["w"]) != (524,348) for r in group):
                raise ValueError("Stage-1 tissue project attribution does not reconcile")
            matches.update({r["field_id"]: name for r in group})
            scopes[name] = "fingerprint_and_count_published_width_384_observed_348"
    else:
        for name in ("p_17Moscow", "p_18_cc0_public_set1"):
            group = [r for r in unclaimed if ((r["h"],r["w"]) == (360,360)) == (name == "p_17Moscow")]
            target = catalog[name]
            if len(group) != target["fields"]:
                raise ValueError("Stage-2 residual project sizes differ from the source")
            obj = sum(r["nuclei"] for r in group)
            if name == "p_17Moscow":
                if obj != target["nuclei"] - 1 or any(abs(np.mean([r[k] for r in group])-target[k]) > .00000051
                        for k in ("snr", "contrast_ratio")):
                    raise ValueError("Moscow's published intensity means do not reconcile")
                scope = "matched_dimensions_snr_contrast_one_fewer_nucleus"
            else:
                if obj != target["nuclei"] or abs(np.mean([r["avg_object_size"] for r in group])-target["avg_object_size"]) > .00000051:
                    raise ValueError("Public-domain histology residuals do not reconcile")
                scope = "matched_dimensions_count_mean_area_intensity_means_disagree"
            matches.update({r["field_id"]: name for r in group})
            scopes[name] = scope
    if set(matches) != {r["field_id"] for r in stats}:
        raise ValueError("Unresolved source-project assignments")


def _signature(path, dsb):
    from nuclei.kromp_data import read_fluorescence
    if dsb:
        with Image.open(path) as photo:
            image = np.asarray(photo.convert("L"))
    else:
        image = read_fluorescence(path)
    import hashlib
    native = np.ascontiguousarray(image, dtype="<f4")
    checksum = hashlib.sha256(str(native.shape).encode() + native.tobytes()).hexdigest()
    thumbs = []
    for reflected in (native, native[:,::-1]):
        for angle in range(4):
            small = Image.fromarray(np.rot90(reflected,angle)).resize((32,32),Image.Resampling.BOX)
            arr = np.array(small, dtype=float).ravel()
            arr -= arr.mean()
            norm = np.linalg.norm(arr)
            thumbs.append(arr/norm if norm else arr)
    return checksum, thumbs


def overlap(all_fields, data, out):
    from nuclei.data import read_manifest as bbbc039
    from nuclei.kromp_data import read_manifest as kromp
    from nuclei.fresh_data import read_manifest as bilkent
    from nuclei.refinement_data import read_manifest as aitslab
    others = data.parent.parent
    bank = [(stage, row["id"], (data if stage == "stage1" else data/stage) / row["image"])
            for stage, native in all_fields.items() for row in native]
    labeled = len(bank)
    for ds, fields in (("BBBC039", bbbc039(others/"bbbc039")), ("Kromp", kromp(others/"kromp")),
                       ("Bilkent", bilkent(others/"fresh")), ("Aitslab", aitslab(others/"refinement"))):
        bank.extend((ds, f.id, f.image) for f in fields)
    signatures = [_signature(path, ds.startswith("stage")) for ds, _, path in bank]
    values = np.asarray([s[1] for s in signatures])
    sims = (values[:labeled].reshape(-1,1024) @ values[:,0].T).reshape(labeled,8,len(bank)).max(axis=1)
    for stage in all_fields:
        counts, maxima, flags = Counter(), {}, []
        for i, (ds, ident, _) in enumerate(bank[:labeled]):
            if ds != stage:
                continue
            for j, (other_ds, other_id, _) in enumerate(bank):
                if ds == other_ds and j <= i:
                    continue
                counts[other_ds] += 1
                score = float(sims[i,j])
                if score > maxima.get(other_ds, -2):
                    maxima[other_ds] = score
                if score >= .98 or signatures[i][0] == signatures[j][0]:
                    flags.append({"field_id":ident,"other_dataset":other_ds,"other_id":other_id,"similarity":score})
        _json((out if stage=="stage1" else out/stage)/"overlap.json", {
            "stage": stage, "compared_pairs": dict(counts), "max_thumbnail_correlations": maxima,
            "flagged_pairs": len(flags), "flags":flags, "threshold":.98,
            "method":"Native grayscale float32 pixels and dimensions hashed exactly, plus maximum normalized 32×32 "
                     "box-filtered thumbnail correlation under eight rotations/reflections. Color fields use fixed Pillow "
                     "luminance, as in inference. This whole-field screen can miss partial crops. The project's separate "
                     "geometric registration screen compares against the same cohorts and supplies positive controls.",
            "crop_screen":"results/bbbc038_provenance/crop_audit.json",
        })


def prepare_cohorts(data, out):
    from research.bbbc038_provenance import ARCHIVES, FILES
    data, out = Path(data), Path(out)
    catalog = projects(data/"archives")
    all_projects = {s:set(c) for s,c in catalog.items()}
    shared = all_projects["stage1"] & all_projects["stage2"]
    anchors = bbbc018_matches(data)
    out.mkdir(parents=True, exist_ok=True)
    _csv(out/"bbbc018_original_matches.csv", anchors)
    all_native, stage_fields = {}, {}
    for stage in FILES:
        src = data if stage == "stage1" else data/stage
        dest = out if stage == "stage1" else out/stage
        dest.mkdir(exist_ok=True)
        raw = read_rows(src/"native_fields.csv")
        all_native[stage] = raw
        stats = read_stats(src)
        matches, scopes = recover(stats, catalog[stage], anchors if stage=="stage1" else ())
        resolve_exceptions(stage, stats, catalog[stage], matches, scopes)
        audited, manifest, groups = [], [], []
        by_id = {r["field_id"]:r for r in stats}
        for name, desc in catalog[stage].items():
            measured = [r for r in stats if matches[r["field_id"]] == name]
            groups.append(dict(**desc, match_scope=scopes[name], project_shared_across_stages=int(name in shared),
                               original_table_split="validation" if stage=="stage1" else "test",
                               measured_fields=len(measured), measured_nuclei=sum(r["nuclei"] for r in measured),
                               **{f"measured_{k}":float(np.mean([r[k] for r in measured])) for k in
                                  ("h","w","avg_object_size","snr","contrast_ratio")}))
        _csv(dest/"projects.csv", groups)
        overlap_ids = {}
        if stage=="stage2":
            for pair in STAGE2_CROP_PAIRS:
                expanded = [next(r["id"] for r in raw if r["id"].startswith(prefix)) for prefix in pair]
                if matches[expanded[0]] != matches[expanded[1]]:
                    raise ValueError("Within-stage overlap crosses source projects")
                overlap_ids.update({expanded[0]:expanded[1], expanded[1]:expanded[0]})
        for rec in raw:
            key = rec["id"]
            name = matches[key]
            desc = catalog[stage][name]
            fluorescence = all(x.strip() in ("Default","Superbig") for x in desc["image_group"].split(","))
            weak = name == "p_17Moscow" and stage=="stage2"
            eligible = fluorescence and not weak and name != "bbbc022"
            modality = "fluorescence" if fluorescence else "brightfield_histology"
            stratum = ("verified_fluorescence" if eligible else "count_discrepant_fluorescence"
                       if fluorescence else "excluded_nonfluorescence")
            level = ("direct_original_pixel_match" if name=="bbbc018" else "published_aggregate_fingerprint"
                     if fluorescence and not weak else scopes[name])
            grouping = "published_source_project"
            metadata = dict(source_project=name, modality=modality, evidence=level, group=name,
                            stratum=stratum, eligible=int(eligible), grouping_level=grouping,
                            project_shared_across_stages=int(name in shared))
            manifest.append({**rec, **metadata})
            audited.append(dict(**by_id[key], split="test", stage=stage, **metadata,
                                image_group=desc["image_group"], source_stain=desc["stain"],
                                published_cell_type=desc["cell_type"], attribution_scope=scopes[name],
                                explicit_published_dye=int(bool(desc["stain"])),
                                direct_original_file=int(name=="bbbc018"),
                                partial_crop_peer=overlap_ids.get(key,""),
                                omit_in_crop_sensitivity=int(key in overlap_ids and key>overlap_ids[key])))
        _csv(src/"manifest.csv", manifest)
        _atomic_write(dest/"manifest.csv",(src/"manifest.csv").read_bytes())
        _csv(dest/"fields.csv",audited)
        stage_fields[stage]=audited
    overlap(all_native,data,out)
    for stage, raw in all_native.items():
        dest = out if stage=="stage1" else out/stage
        src = data if stage=="stage1" else data/stage
        rows = stage_fields[stage]
        eligible=[r for r in rows if r["eligible"]]
        provenance = {
            "source":"https://bbbc.broadinstitute.org/BBBC038", "paper":"https://doi.org/10.1038/s41592-019-0612-7",
            "reference_code":"https://github.com/carpenterlab/2019_caicedo_dsb/blob/7ce8dd12be9d5ca3fe719a3a2e62bba42b63e3bb/11-dataset-metadata.ipynb",
            "author_classes":"https://github.com/carpenterlab/2019_caicedo_dsb/blob/7ce8dd12be9d5ca3fe719a3a2e62bba42b63e3bb/12-image-groups.ipynb",
            "source_table":"https://data.broadinstitute.org/bbbc/BBBC038/metadata.xlsx",
            "direct_source":"https://bbbc.broadinstitute.org/BBBC018",
            "stage":stage, "archive_sha256":{k:ARCHIVES[k] for k in (*FILES[stage][:2],"metadata.xlsx","BBBC018_v1_images.zip")},
            "license":"BBBC038v1 is released under CC0. Original BBBC018 reference files used only for provenance remain under their source terms.",
            "population":"All scored Public stage-1 or Private stage-2 fields in the original solution, as applicable. "
                         "Ignored stage-2 entries have dummy RLEs and are excluded. Input PNGs are byte-exact. Decode "
                         "one-based column-major RLEs in original per-image CSV row order and reject overlapping support.",
            "source_identity":"The original paper links to its source-matching notebooks. The per-ID CSVs they read are "
                "not distributed there. Reconstruct published project assignments using count, mean nucleus area per "
                "image, SNR and contrast ratio computed from the original image and the released label. Search subsets "
                "matching project sums, verify all independent mean fingerprints to published precision, and report "
                "dimension and other discrepancies explicitly in projects.csv. Recorded scopes bound each subset search. "
                "These recover the paper's experiment aggregate rather than named original files, except where matched "
                "to raw BBBC018 fluorescence crops. For each such crop, all 65,536 source pixels agree exactly after "
                "a monotone gray-level conversion. Across the other projects, the published matching process and any "
                "unrecorded resizing can introduce uncertainty about physical origins. For example, in stage 1 the "
                "p_16ure_pig and p_17_forum_nelson_diff singleton groups have 519×253 released fields and 512×512 "
                "published original dimensions. Plate, donor, institution and parent-field identities are generally unavailable.",
            "fluorescence":"Default and Superbig are the original study's small- and large-fluorescent image classes. "
                "These assignments describe microscopy modality. When a dye is absent in the source table it remains "
                "unspecified. TissueBW, PinkAndPurple and Purple are excluded. Achromaticity alone is not a modality label.",
            "provenance_exceptions":"Four stage-1 histology fields have a published crop width of 384 versus measured "
                "348, with the remaining identity fingerprints agreeing. Six stage-2 histology fields have discrepant "
                "intensity means. Sixteen stage-2 Moscow fields match image size, SNR and CR but have one fewer object "
                "than the source table. Count-discrepant fluorescence is reported separately from the primary cohort.",
            "overlap":"The original BBBC039 collection is sampled from BBBC022. No identified stage-1 or stage-2 test "
                "project in the released table is BBBC022. A negative image registration cannot establish biological "
                "independence. All source projects represented in both held-out rosters are explicitly flagged.",
            "shared_test_projects": sorted(shared), "all_stage1_test_projects":sorted(all_projects["stage1"]),
        }
        _json(src/"provenance.json",provenance)
        _atomic_write(dest/"provenance.json",(src/"provenance.json").read_bytes())
        _json(dest/"cohort.json", {
            "dataset":"BBBC038v1", "stage":stage, "source":provenance["source"],
            "manifest_sha256":_sha256(dest/"manifest.csv"),"fields_csv_sha256":_sha256(dest/"fields.csv"),
            "provenance_sha256":_sha256(dest/"provenance.json"),"projects_sha256":_sha256(dest/"projects.csv"),
            "overlap_sha256":_sha256(dest/"overlap.json"), "fields":len(rows), "strict_fields":len(eligible),
            "strict_source_projects":len({r["source_project"] for r in eligible}),
            "strict_contact_eligible_fields":sum(r["pairs"]>0 for r in eligible),
            "strict_contact_eligible_projects":len({r["source_project"] for r in eligible if r["pairs"]>0}),
            "reference_totals":{k:sum(r[k] for r in rows) for k in ("nuclei","visible","pairs","isolated")},
            "strict_reference_totals":{k:sum(r[k] for r in eligible) for k in ("nuclei","visible","pairs","isolated")},
            "stage2_partial_crop_sensitivity_omit":sorted(r["field_id"] for r in rows if r["omit_in_crop_sensitivity"]),
            "group":"Published source experiment. Independence between experimental projects is an inferential assumption.",
            "inclusion":"Strict primary includes recovered author-class fluorescence projects whose released reference "
                        "object counts and area/intensity fingerprints match. Later field per registered within-stage "
                        "crop pair is omitted only in the separate sensitivity. Preserve all source field rows.",
        })
