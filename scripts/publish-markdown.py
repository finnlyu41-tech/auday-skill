#!/usr/bin/env python3
"""Publish native Auday summaries from a verified snapshot to a local sync folder."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile


STATE_FILE = 'dropbox-daily-summary-state.json'
HOURS_SECTION = '\n## 小时总结\n\n'.encode('utf-8')
NO_DAILY = '当天暂无已完成的每日总结。'.encode('utf-8')
HOUR_HEADING = re.compile(rb'^### (\d{2}:\d{2})$', re.MULTILINE)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, data, create_only=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix='.auday-copy-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(data)
        if create_only:
            if os.name == 'nt':
                os.rename(temporary, path)
            else:
                os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def is_link(path):
    return path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction())


def safe_child(root, relative):
    for part in relative.split('/'):
        if not part or part in ('.', '..') or '\\' in part or ':' in part:
            raise ValueError(f'Invalid relative Markdown path: {relative}')
        root = root / part
        if is_link(root):
            raise ValueError(f'Link found in Markdown path: {relative}')
    return root


def select_summaries(connection, manifest):
    by_id = {entry['id']: entry for entry in manifest['records']}
    days = defaultdict(lambda: ([], []))
    hourly = daily = 0
    rows = connection.execute(
        "SELECT id, kind, body FROM records "
        "WHERE (kind='summary' AND id GLOB 'summary:*') OR kind='reflection'"
    )
    for identity, kind, body in rows:
        row = json.loads(body)
        payload = row['payload']
        scope = payload.get('savedSourceScope')
        scope_kind = scope.get('kind') if isinstance(scope, dict) else None
        missing_scope = 'savedSourceScope' not in payload
        if kind == 'summary' and re.fullmatch(r'summary:\d+', identity):
            summary = payload.get('summary')
            if scope_kind != 'hour' and not (
                missing_scope and row.get('state') == 'saved'
                and isinstance(summary, str) and summary.strip()
            ):
                continue
            start = datetime.fromisoformat(row['start'])
            if scope_kind != 'hour' and (
                start.tzinfo is None or start.minute or start.second or start.microsecond
            ):
                continue
            hourly += 1
            title = start.strftime('%H:%M')
            period = 1
        elif kind == 'reflection' and re.fullmatch(r'reflection:\d+:current', identity):
            reflection = payload.get('reflection')
            has_review_shape = missing_scope and isinstance(reflection, dict) and bool(reflection)
            if (payload.get('isDraft') is not False or row.get('state') != 'complete'
                    or (scope_kind != 'review' and not has_review_shape)):
                continue
            daily += 1
            title = '每日总结'
            period = 0
        else:
            continue
        source = by_id[identity]
        day = source['date']
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', day):
            raise ValueError('Auday summary has no valid source date.')
        text = row['text']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Native Auday summary has no readable text.')
        record = (int(identity.split(':')[1]), title, source['path'],
                  manifest['files'][source['path']], text.encode('utf-8'))
        days[day][period].append(record)
    return days, hourly, daily


def render_day(day, daily, hourly):
    parts = [f'# {day}\n\n## 每日总结\n\n'.encode('utf-8')]
    parts.extend(row[4] + b'\n\n' for row in sorted(daily))
    if not daily:
        parts.append(NO_DAILY + b'\n\n')
    parts.append(HOURS_SECTION[1:])
    for _, title, _, _, text in sorted(hourly):
        parts.append(f'### {title}\n\n'.encode('utf-8') + text + b'\n\n')
    if not hourly:
        parts.append('当天暂无小时总结。\n'.encode('utf-8'))
    return b''.join(parts).rstrip(b'\n') + b'\n'


def drops_summary_slots(current, generated):
    if current.count(HOURS_SECTION) != 1 or generated.count(HOURS_SECTION) != 1:
        return True
    old_daily, _, old_hours = current.partition(HOURS_SECTION)
    new_daily, _, new_hours = generated.partition(HOURS_SECTION)
    return ((NO_DAILY not in old_daily and NO_DAILY in new_daily)
            or bool(Counter(HOUR_HEADING.findall(old_hours)) - Counter(HOUR_HEADING.findall(new_hours))))


def verify_sources(library, rows):
    for _, _, name, source_digest, text in rows:
        payload = safe_child(library, name).read_bytes()
        if sha(payload) != source_digest or text not in payload:
            raise ValueError('Auday summary text differs from the verified Markdown snapshot.')


def file_receipt(path, digest):
    stat = path.stat()
    return [digest, stat.st_size, stat.st_mtime_ns]


def valid_destination(library, destination):
    if (not library.is_dir() or not destination.is_absolute() or not destination.parent.is_dir()
            or is_link(destination) or destination.resolve() != destination
            or destination.is_relative_to(library.parent.resolve())):
        raise ValueError('An existing Auday library and an ordinary, separate destination are required.')


def publish(library, destination, managed, lock, profile_lock, preview=False, expected_snapshot=None):
    valid_destination(library, destination)
    state_path = library.parent / STATE_FILE
    with profile_lock(library.parent), lock(library / '.library.lock', blocking=False):
        manifest = managed._load_manifest(library)
        if not manifest or (library / '.pending').exists():
            raise ValueError('Auday Markdown has an unfinished publication.')
        if expected_snapshot is not None and manifest['snapshot'] != expected_snapshot:
            raise ValueError('Auday Markdown changed after the phone sync.')
        database = library.parent / 'library.sqlite'
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as connection:
            metadata = dict(connection.execute(
                "SELECT key, value FROM metadata WHERE key IN ('snapshot', 'sourceSnapshotAt', 'syncedAt')"
            ))
            if any(manifest.get(key) != json.loads(metadata.get(key, 'null'))
                   for key in ('snapshot', 'sourceSnapshotAt', 'syncedAt')):
                raise ValueError('Auday Markdown does not match the current SQLite snapshot.')
            days, hourly, daily = select_summaries(connection, manifest)

        if not days:
            raise ValueError('No supported native summaries were found.')

        previous = json.loads(state_path.read_bytes()) if not preview and state_path.exists() else {}
        if previous and Path(previous['destination']) != destination:
            raise ValueError('This Auday profile already publishes summaries to a different destination.')
        prior = previous.get('files', {})
        pending = previous.get('pending', {})
        state = prior.copy()
        history = sorted(prior.keys() - {f'{day}.md' for day in days})
        preserved_edits = []
        changes = {}
        for day, (daily_rows, hourly_rows) in sorted(days.items()):
            relative = f'{day}.md'
            target = safe_child(destination, relative)
            old = prior.get(relative)
            markdown = render_day(day, daily_rows, hourly_rows)
            expected = sha(markdown)
            current = target.read_bytes() if target.exists() else None
            if current == markdown:
                state[relative] = file_receipt(target, expected)
                continue
            if current is not None:
                actual = sha(current)
                owned = (old is not None and actual == old[0]) or actual in pending.get(relative, [])
                if not owned:
                    preserved_edits.append(relative)
                    continue
                if drops_summary_slots(current, markdown):
                    history.append(relative)
                    continue
            elif old is not None:
                # A previously published file may have been removed outside Auday.
                preserved_edits.append(relative)
                continue
            verify_sources(library, daily_rows + hourly_rows)
            changes[relative] = (current, markdown, expected)

        if not preview and changes:
            journal = {name: [digest] for name, (_, _, digest) in changes.items()}
            for name in pending.keys() & changes.keys():
                journal[name] = sorted(set(journal[name]) | set(pending[name]))
            write_atomic(state_path, json.dumps({
                'destination': str(destination), 'files': state, 'pending': journal,
            }, ensure_ascii=False).encode('utf-8'))

        for relative, (before, markdown, expected) in changes.items():
            target = safe_child(destination, relative)
            current = target.read_bytes() if target.is_file() else None
            if current != before:
                raise ValueError(f'The destination changed during publication: {relative}')
            write_atomic(target, markdown, create_only=before is None)
            if sha(target.read_bytes()) != expected:
                raise OSError(f'Could not verify the copied summary: {relative}')
            state[relative] = file_receipt(target, expected)

        if not preview:
            write_atomic(state_path, json.dumps({
                'destination': str(destination), 'files': state,
            }, ensure_ascii=False).encode('utf-8'))

    return {
        'snapshot': manifest['sourceSnapshotAt'], 'sourceSnapshotCurrent': manifest.get('sourceSnapshotCurrent'),
        'hourly': hourly, 'daily': daily,
        'files': len(state), 'bytes': sum(row[1] for row in state.values()),
        'copied': len(changes), 'retired': 0, 'updatedFiles': list(changes),
        'preservedHistory': sorted(history), 'preservedEdits': preserved_edits,
    }


def run_auday(skill, library, command):
    if os.name == 'nt':
        bootstrap = ['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                     '-File', str(skill / 'scripts' / 'bootstrap.ps1')]
    else:
        bootstrap = ['/bin/sh', str(skill / 'scripts' / 'bootstrap.sh')]
    args = bootstrap + ['--home', str(library.parent.parent), '--profile', library.parent.name, command]
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    completed = subprocess.run(args, check=True, stdout=subprocess.PIPE, encoding='utf-8', env=env)
    return json.loads(completed.stdout)


def update_index(skill, library):
    status = run_auday(skill, library, 'index-status')
    if status.get('configured') and (status.get('stale') or not status.get('indexed')):
        run_auday(skill, library, 'index')
        status = run_auday(skill, library, 'index-status')
    if not status.get('configured'):
        return {'status': 'not_configured'}
    if status.get('stale') or not status.get('indexed'):
        raise ValueError('Auday semantic index did not verify.')
    return {'status': 'ready', 'recordCount': status['recordCount']}


def sync_and_publish(skill, library, do_publish, recovery_skill=None):
    result = {'sync': run_auday(skill, library, 'sync')}
    sync = result['sync']
    if sync.get('needsUserDecision') or not sync.get('snapshot'):
        result['dropboxPublication'] = {'status': 'waiting_for_sync'}
        return result
    try:
        if sync.get('libraryStatus') != 'ready':
            if recovery_skill is None:
                raise ValueError('Auday local Markdown requires recovery before publication.')
            result['localLibraryRecovery'] = run_auday(recovery_skill, library, 'library')
            recovered = result['localLibraryRecovery']
            if recovered.get('status') != 'ready' or recovered.get('snapshot') != sync['snapshot']:
                raise ValueError('Auday local Markdown recovery did not verify.')
        result['dropboxPublication'] = {'status': 'written_to_sync_folder', **do_publish(sync['snapshot'])}
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        result['dropboxPublication'] = {'status': 'failed', 'error': str(error)}
    try:
        result['semanticIndex'] = update_index(skill, library)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        result['semanticIndex'] = {'status': 'failed', 'error': str(error)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--skill', type=Path, required=True, help='Installed Auday skill directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true', help='Publish to a separate preview folder without saving a receipt')
    mode.add_argument('--sync', action='store_true', help='Sync once, publish Dropbox summaries, and refresh the existing index')
    parser.add_argument('--recovery-skill', type=Path, help='Optional compatible skill used only for offline Markdown recovery')
    args = parser.parse_args()
    if args.recovery_skill and not args.sync:
        parser.error('--recovery-skill requires --sync')
    args.library = args.library.absolute()
    args.destination = args.destination.absolute()
    args.skill = args.skill.absolute()
    sys.path.insert(0, str(args.skill / 'scripts'))
    from auday import profile_operation_lock
    import managed_library
    from platform_utils import exclusive_file_lock

    def run_publication(expected_snapshot=None):
        return publish(args.library, args.destination, managed_library, exclusive_file_lock,
                       profile_operation_lock, args.preview, expected_snapshot)

    try:
        if args.sync:
            result = sync_and_publish(args.skill, args.library, run_publication, args.recovery_skill)
        else:
            result = run_publication()
        print(json.dumps(result), flush=True)
        if args.sync and any(result.get(key, {}).get('status') in ('failed', 'waiting_for_sync')
                             for key in ('dropboxPublication', 'semanticIndex')):
            return 1
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
