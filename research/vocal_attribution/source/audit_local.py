"""Verify the source audit; optionally reproduce it from the external contest date directory.

No audio/video decoding, OCR, model inference, downloads, or source writes.
Only Python's standard library is required. Paths to external inputs are not archived.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import struct

PACKAGE = Path(__file__).resolve().parent
VERSION = 'vocal-attribution-source-audit-v1'
MISSING = {'', 'NA', 'NaN', 'nan'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(name):
    return json.loads((PACKAGE / name).read_text(encoding='utf-8'))


def text(raw):
    return raw.rstrip(b'\0').decode('utf-8', errors='replace')


def load_table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if not reader.fieldnames or any(None in row or None in row.values() for row in rows):
            raise ValueError('Non-rectangular CSV: ' + path.name)
    return reader.fieldnames, rows


def profile_csv(name, headers, rows):
    missing = {key: sum(row[key] in MISSING for row in rows) for key in headers}
    report = {
        'file': name, 'rows': len(rows), 'columns': len(headers), 'headers': headers,
        'missing_by_column': {k: v for k, v in missing.items() if v},
        'all_columns_missing_rows': sum(all(row[k] in MISSING for k in headers) for row in rows),
        'exact_duplicate_rows': len(rows) - len({tuple(row[k] for k in headers) for row in rows}),
    }
    if name.startswith('Data01'):
        report['call_counts'] = dict(Counter(row['CallType'] for row in rows))
        report['call_missing_counts'] = {
            call: {k: sum(row[k] in MISSING for row in rows if row['CallType'] == call)
                   for k in ('F02', 'PulseRate')}
            for call in sorted(report['call_counts'])}
        report['date_location_calltype_unique'] = len({(r['Date'], r['Location'], r['CallType']) for r in rows})
        report['recording_id_column_present'] = False
    elif name.startswith('Data02'):
        pairs = Counter(row['expID'] for row in rows)
        report.update(
            expID_unique=len(pairs), expID_row_multiplicity=dict(Counter(str(v) for v in pairs.values())),
            expID_type_unique=len({(r['expID'], r['Type']) for r in rows}) == len(rows),
            track_counts_by_call={call: dict(Counter(r['PlaybackTrack'] for r in rows if r['CallType'] == call))
                                 for call in sorted({r['CallType'] for r in rows})},
            natural_track_unique=len({r['PlaybackTrack'] for r in rows if r['Type'] == 'call'}),
            approach_flag_events=sum(r['ApproachYesNo'] == '1' for r in rows),
            approach_nonmissing_latency=sum(r['ApproachLatency'] not in MISSING for r in rows),
            approach_flag_latency_disagreements=sum((r['ApproachYesNo'] == '1') != (r['ApproachLatency'] not in MISSING) for r in rows),
            head_event_time_missing=sum(r['HeadsUpYesNo'] == '1' and r['HeadsUpLatency'] in MISSING for r in rows),
            vocal_post_event_time_missing=sum(float(r['VocalNcalls']) > 0 and r['VocalLatency'] in MISSING for r in rows),
            media_filename_column_present=False,
        )
    else:
        nums = [float(r[k]) for r in rows for k in headers if r[k] not in MISSING]
        report.update(finite_by_column={k: len(rows) - missing[k] for k in headers},
                      numeric_min=min(nums), numeric_max=max(nums), recording_id_column_present=False)
    return report


def wav_metadata(name, path):
    data = path.read_bytes()
    if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError('Unsupported WAV container: ' + name)
    pos = 12
    chunks, labels, bext = [], [], None
    data_size = 0
    audio_format = None
    while pos + 8 <= len(data):
        tag = data[pos:pos + 4]
        n = struct.unpack_from('<I', data, pos + 4)[0]
        payload = data[pos + 8:pos + 8 + n]
        if len(payload) != n:
            raise ValueError('Truncated RIFF chunk: ' + name)
        chunks.append({'id': tag.decode('latin1'), 'offset': pos, 'payload_bytes': n})
        if tag == b'fmt ':
            values = struct.unpack_from('<HHIIHH', payload)
            audio_format = dict(zip(('format_tag', 'channels', 'sample_rate', 'byte_rate', 'block_align', 'bits_per_sample'), values))
        elif tag == b'data':
            data_size += n
        elif tag == b'bext' and n >= 602:
            bext = {key: text(payload[s:e]) for key, s, e in (
                ('description', 0, 256), ('originator', 256, 288), ('originator_reference', 288, 320),
                ('origination_date', 320, 330), ('origination_time', 330, 338), ('coding_history', 602, n))}
            bext.update(time_reference_samples=struct.unpack_from('<Q', payload, 338)[0],
                        version=struct.unpack_from('<H', payload, 346)[0],
                        reserved_identity_bytes_all_zero=not any(payload[348:602]))
        elif tag == b'LBL ':
            values = [float(v) for v in re.findall(rb'[+-]?\d+(?:\.\d+)?[eE][+-]\d+', payload)]
            names = [v.decode('ascii') for v in re.findall(rb'call_[A-Za-z0-9_]+', payload)]
            labels.append({'offset': pos, 'numeric_fields': values, 'labels': names})
        pos += 8 + n + n % 2
    if pos != len(data) or audio_format is None:
        raise ValueError('Incomplete RIFF parse: ' + name)
    return {'file': name, 'file_bytes': len(data), 'declared_riff_bytes': struct.unpack_from('<I', data, 4)[0] + 8,
            'parsed_end_offset': pos, 'format': audio_format, 'duration_seconds': data_size / audio_format['byte_rate'],
            'chunks': chunks, 'bext': bext, 'label_chunks': labels,
            'LIST_INFO_present': any(c['id'] == 'LIST' for c in chunks),
            'iXML_or_ID3_present': any(c['id'] in ('iXML', 'ID3 ', 'id3 ') for c in chunks)}


def mp4_metadata(name, path):
    data = path.read_bytes()
    boxes, clocks, properties, tracks = [], [], [], []
    containers = {b'moov', b'trak', b'mdia', b'minf', b'dinf', b'stbl', b'edts', b'udta', b'meta', b'ilst',
                  b'mvex', b'moof', b'traf', b'mfra'}

    def walk(start, end, parent=''):
        pos = start
        while pos + 8 <= end:
            size, tag = struct.unpack_from('>I4s', data, pos)
            header = 8
            if size == 1:
                size = struct.unpack_from('>Q', data, pos + 8)[0]
                header = 16
            elif size == 0:
                size = end - pos
            if size < header or pos + size > end:
                raise ValueError('Invalid MP4 box bounds')
            box_path = parent + '/' + tag.decode('latin1')
            payload = data[pos + header:pos + size]
            boxes.append({'path': box_path, 'offset': pos, 'size': size})
            if tag in (b'mvhd', b'mdhd'):
                version = payload[0]
                created = struct.unpack_from('>Q' if version else '>I', payload, 4)[0]
                offset = 20 if version else 12
                clocks.append({'path': box_path, 'offset': pos, 'creation_time_1904_seconds': created,
                               'creation_time_decoded': str(dt.datetime(1904, 1, 1) + dt.timedelta(seconds=created)),
                               'timescale': struct.unpack_from('>I', payload, offset)[0],
                               'duration': struct.unpack_from('>Q' if version else '>I', payload, offset + 4)[0]})
            if tag == b'tkhd':
                tracks.append({'offset': pos, 'container_track_id': struct.unpack_from('>I', payload, 20 if payload[0] else 12)[0]})
            if tag == b'Xtra':
                length = struct.unpack_from('>I', payload, 4)[0]
                key = text(payload[8:8 + length])
                # Necessary identifier for the documented PKEY_DateAcquired property; never a subject ID.
                if key != '{2CBAA8F5-D81F-47CA-B17A-F8D822300131} 100':
                    raise ValueError('Unrecognized Xtra property; inspect explicitly before archiving.')
                filetime = struct.unpack_from('<Q', payload, len(payload) - 8)[0]
                properties.append({'path': box_path, 'offset': pos, 'property': 'System.DateAcquired',
                                   'filetime': filetime, 'decoded': str(dt.datetime(1601, 1, 1) + dt.timedelta(microseconds=filetime // 10)),
                                   'meaning': 'File/media acquisition date; not proof of recording date or timezone.'})
            if tag in containers:
                walk(pos + header + (4 if tag == b'meta' else 0), pos + size, box_path)
            elif parent.endswith('/ilst'):
                walk(pos + header, pos + size, box_path)
            pos += size
        if pos != end:
            raise ValueError('Unparsed MP4 tail')

    walk(0, len(data))
    relevant = [b for b in boxes if any(s in b['path'] for s in ('/udta', '/uuid'))]
    markers = (b'<x:xmpmeta', b'<rdf:RDF', b'<?xpacket', b'XMP_')
    return {'file': name, 'file_bytes': len(data), 'parsed_box_count': len(boxes), 'clocks': clocks,
            'metadata_boxes': relevant, 'properties': properties, 'container_tracks': tracks,
            'xmp_marker_offsets': {m.decode('ascii'): [s.start() for s in re.finditer(re.escape(m), data)] for m in markers},
            'explicit_experiment_or_playback_key_found': False,
            'limitations': 'Container metadata only; no pixel, caption, waveform, or compressed-payload semantic analysis.'}


def collect(data_dir, inventory):
    root = data_dir.resolve(strict=True)
    paths = {}
    for item in inventory['files']:
        source = root / item['file']
        if not source.is_file():
            source = root / item['zenodo_file_name']
        resolved = source.resolve(strict=True)
        if source.is_symlink() or not resolved.is_relative_to(root):
            raise ValueError('Source must be a regular file inside --data-dir')
        if source.stat().st_size != item['bytes'] or digest(source) != item['sha256']:
            raise ValueError('External source changed: ' + item['file'])
        paths[item['file']] = source
    tables = {name: load_table(path) for name, path in paths.items() if name.startswith('Data')}
    profiles = [profile_csv(name, *tables[name]) for name in sorted(tables)]
    waves = [wav_metadata(name, paths[name]) for name in sorted(paths) if name.endswith('.wav')]
    videos = [mp4_metadata(name, paths[name]) for name in sorted(paths) if name.endswith('.mp4')]
    data01 = next(rows for name, (headers, rows) in tables.items() if name.startswith('Data01'))
    data02 = next(rows for name, (headers, rows) in tables.items() if name.startswith('Data02'))
    candidates = []
    for wave in waves:
        for label in wave['label_chunks']:
            if len(label['numeric_fields']) != 2 or len(label['labels']) != 1:
                raise ValueError('Unexpected WAV label format')
            start, end = label['numeric_fields']
            call = label['labels'][0].removeprefix('call_')
            subset = [(i, row) for i, row in enumerate(data01) if row['CallType'] == call]
            i, row = min(subset, key=lambda x: abs(float(x[1]['Duration']) - (end - start)))
            candidates.append({'wav': wave['file'], 'label_start_seconds': start, 'label_end_seconds': end,
                               'label_duration_seconds': end - start, 'call_label': call,
                               'nearest_Data01_csv_line': i + 2, 'nearest_duration_seconds': float(row['Duration']),
                               'duration_difference_seconds': abs(float(row['Duration']) - (end - start)),
                               'nearest_date': row['Date'], 'nearest_location': row['Location'],
                               'same_call_candidates_within_1ms': sum(abs(float(r['Duration']) - (end - start)) <= .001 for _, r in subset),
                               'identity_confirmed': False, 'evidence': 'Duration and broad call type only; no recording ID.'})
    dates = {p['decoded'][:10] for v in videos for p in v['properties'] if p['property'] == 'System.DateAcquired'}
    if len(dates) != 1:
        raise ValueError('Expected one acquisition-date candidate')
    date = dt.date.fromisoformat(next(iter(dates))).strftime('%d/%m/%Y')
    day = [r for r in data02 if r['Date'] == date and r['Type'] == 'call']
    masks = []
    for call, nums in [('flat', (3, 6, 9)), ('mod', (4, 7, 10)), ('tv', (5, 8, 11))]:
        names = [next(name for name in tables if name.startswith(f'Data{n:02d}')) for n in nums]
        arrays = [[tuple(row[k] in MISSING for k in tables[name][0]) for row in tables[name][1]] for name in names]
        masks.append({'call': call, 'files': names, 'same_missing_cell_mask': all(a == arrays[0] for a in arrays[1:]),
                      'recording_identity_confirmed': False})
    checks = []
    for ref in read_json('references.json')['local_references']:
        if 'line' not in ref:
            continue
        lines = paths[ref['file']].read_text(encoding='utf-8-sig').splitlines()
        actual = lines[ref['line'] - 1]
        if hashlib.sha256(actual.encode('utf-8')).hexdigest() != ref['line_sha256']:
            raise ValueError('R line reference changed')
        checks.append({'file': ref['file'], 'line': ref['line'], 'line_hash_verified': True})
    return {'version': VERSION, 'source_files_verified': len(paths), 'csv': profiles, 'wav': waves, 'mp4': videos,
            'cross_representation_missingness': masks, 'wav_duration_candidates': candidates,
            'video_date_candidate': {'date': date, 'experiment_pairs': len(day),
                'candidate_records': [{k: r[k] for k in ('expID', 'Context', 'CallType', 'PlaybackTrack', 'Distance', 'Npenguins')} for r in day],
                'identity_confirmed': False, 'two_date_fields_independent': False,
                'limitation': 'Acquisition/creation metadata does not establish recording date, timezone, trial ID, or response source.'},
            'R_line_references_verified': checks, 'semantic_media_analysis_performed': False}


def verify_archive():
    manifest = read_json('archive_manifest.json')
    if manifest['version'] != VERSION:
        raise ValueError('Unknown source archive version')
    for name, expected in manifest['sha256'].items():
        file = (PACKAGE / name).resolve()
        if not file.is_relative_to(PACKAGE) or digest(file) != expected:
            raise ValueError('Changed archived file: ' + name)
    inventory, evidence = read_json('inventory.json'), read_json('evidence.json')
    if len(inventory['files']) != 20 or evidence['source_files_verified'] != 20:
        raise ValueError('Expected the 20 registered source files')
    print('Verified archived code, references, inventory and evidence for 20 external sources; no source files read.')
    return inventory, evidence


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='External original contest date directory; read-only recomputation.')
    args = parser.parse_args()
    inventory, archived = verify_archive()
    if args.data_dir is not None:
        rebuilt = collect(args.data_dir, inventory)
        if rebuilt != archived:
            raise ValueError('Recomputed evidence differs from the archive')
        print('All 20 source SHA-256 hashes and the complete recomputed evidence match the archive.')


if __name__ == '__main__':
    main()
