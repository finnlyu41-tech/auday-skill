"""Regression tests for native summary export and the post-sync entry point."""

from contextlib import nullcontext
from datetime import date
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'publish-markdown.py'
SPEC = importlib.util.spec_from_file_location('publish_markdown', SCRIPT)
publisher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)


def saved(identity, day, hour, text, scope=None, draft=False):
    reflection = identity.startswith('reflection:')
    payload = {'summary': text}
    if reflection:
        payload.update(isDraft=draft, reflection={'text': text})
    if scope is not None:
        payload['savedSourceScope'] = {'kind': scope}
    return (
        identity,
        'reflection' if reflection else 'summary',
        day,
        {
            'payload': payload,
            'state': 'complete' if reflection else 'saved',
            'start': f'{day}T{hour}:00+08:00',
            'text': text,
        },
    )


class PublicationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.profile = root / 'profile'
        self.library = self.profile / 'library'
        self.library.mkdir(parents=True)
        self.destination = root / 'export'
        self.destination.mkdir()
        self.db = sqlite3.connect(self.profile / 'library.sqlite')
        self.addCleanup(self.db.close)
        self.db.executescript(
            'CREATE TABLE metadata(key PRIMARY KEY,value); CREATE TABLE records(id,kind,body);'
        )

    def snapshot(self, tag, *rows):
        metadata = {
            'snapshot': tag, 'sourceSnapshotAt': f'{date.today()}T01:00:00Z',
            'syncedAt': f'{date.today()}T01:01:00Z',
        }
        self.manifest = {**metadata, 'records': [], 'files': {}, 'sourceSnapshotCurrent': False}
        with self.db:
            self.db.execute('DELETE FROM metadata')
            self.db.executemany('INSERT INTO metadata VALUES (?,?)',
                                [(key, json.dumps(value)) for key, value in metadata.items()])
            self.db.execute('DELETE FROM records')
            for index, (identity, kind, day, row) in enumerate(rows):
                name = f'source-{index}.md'
                body = row['text'].encode('utf-8')
                (self.library / name).write_bytes(body)
                self.manifest['records'].append({'id': identity, 'date': day, 'path': name})
                self.manifest['files'][name] = publisher.sha(body)
                self.db.execute('INSERT INTO records VALUES (?,?,?)', (identity, kind, json.dumps(row)))

    def publish(self, expected_snapshot=None):
        managed = SimpleNamespace(_load_manifest=lambda _: self.manifest)
        return publisher.publish(self.library, self.destination, managed,
                                 lambda *_args, **_kwargs: nullcontext(), lambda _: nullcontext(),
                                 expected_snapshot=expected_snapshot)

    def test_old_and_new_shapes_exclude_other_saved_records_and_drafts(self):
        self.snapshot(
            'first',
            saved('summary:2', '2026-01-01', '09:00', 'Hour nine'),
            saved('summary:1', '2026-01-01', '08:00', 'Hour eight', 'hour'),
            saved('reflection:1:current', '2026-01-01', '00:00', 'Daily summary'),
            saved('reflection:2:current', '2026-01-02', '00:00', 'Scoped reflection', 'review'),
            saved('reflection:3:current', '2026-01-03', '00:00', 'Draft', 'review', draft=True),
            saved('summary:4', '2026-01-01', '12:00', 'Wrong scope', 'other'),
            saved('summary:5', '2026-01-01', '12:01', 'Not an hour'),
            saved('overview:2', '2026-01-01', '09:00', 'Duplicate overview'),
        )
        result = self.publish('first')
        text = (self.destination / '2026-01-01.md').read_text(encoding='utf-8')
        self.assertLess(text.index('Daily summary'), text.index('Hour eight'))
        self.assertLess(text.index('Hour eight'), text.index('Hour nine'))
        self.assertNotIn('overview', text)
        self.assertNotIn('Wrong scope', text)
        self.assertNotIn('Not an hour', text)
        self.assertEqual((result['hourly'], result['daily'], result['copied']), (2, 2, 2))
        self.assertFalse((self.destination / '2026-01-03.md').exists())
        self.assertEqual(self.publish()['copied'], 0)

    def test_missing_history_and_manual_edits_do_not_block_new_days(self):
        day_one = saved('summary:1', '2026-01-01', '08:00', 'Historical')
        day_two = saved('summary:2', '2026-01-02', '08:00', 'Original')
        day_three = saved('summary:3', '2026-01-03', '08:00', 'Keep this hour')
        self.snapshot('first', day_one, day_two, day_three,
                      saved('summary:4', '2026-01-03', '09:00', 'Keep this other hour'))
        self.publish()
        manual = self.destination / '2026-01-02.md'
        manual.write_bytes(b'User edit\n')
        self.snapshot('second', day_two, day_three,
                      saved('summary:5', '2026-01-04', '08:00', 'New hour'))
        result = self.publish()
        self.assertEqual(result['updatedFiles'], ['2026-01-04.md'])
        self.assertEqual(result['preservedHistory'], ['2026-01-01.md', '2026-01-03.md'])
        self.assertEqual(result['preservedEdits'], ['2026-01-02.md'])
        self.assertEqual(manual.read_bytes(), b'User edit\n')
        self.assertIn(b'Keep this other hour', (self.destination / '2026-01-03.md').read_bytes())
        self.assertTrue((self.destination / '2026-01-01.md').is_file())
        self.assertEqual(self.publish()['copied'], 0)
        self.assertEqual(self.publish()['preservedEdits'], ['2026-01-02.md'])

    def test_aborted_write_is_recognized_on_a_later_snapshot(self):
        day = '2026-01-01'
        self.snapshot('first', saved('summary:1', day, '08:00', 'First generation'))
        real_write = publisher.write_atomic

        def interrupt_after_write(path, data, create_only=False):
            real_write(path, data, create_only)
            if path.name == f'{day}.md':
                raise OSError('synthetic interruption')

        with patch.object(publisher, 'write_atomic', side_effect=interrupt_after_write):
            with self.assertRaisesRegex(OSError, 'synthetic interruption'):
                self.publish()
        self.snapshot('second', saved('summary:1', day, '08:00', 'Second generation'))
        self.assertEqual(self.publish()['copied'], 1)
        self.assertIn(b'Second generation', (self.destination / f'{day}.md').read_bytes())

    def test_publication_refuses_an_unverified_snapshot(self):
        self.snapshot('first', saved('summary:1', '2026-01-01', '08:00', 'An hour'))
        with self.assertRaisesRegex(ValueError, 'changed after'):
            self.publish('some other snapshot')
        (self.library / '.pending').mkdir()
        with self.assertRaisesRegex(ValueError, 'unfinished'):
            self.publish('first')
        self.assertFalse(list(self.destination.iterdir()))


class SyncTest(unittest.TestCase):
    def test_sync_recovers_the_local_library_then_publishes_and_updates_index(self):
        calls = []

        def auday(skill, library, command):
            calls.append((skill, command))
            results = {
                'sync': {'snapshot': 'current', 'libraryStatus': 'failed'},
                'library': {'snapshot': 'current', 'status': 'ready'},
                'index-status': {'configured': True, 'stale': not any(c == 'index' for _, c in calls),
                                 'indexed': True, 'recordCount': 2},
                'index': {},
            }
            return results[command]

        def publish(snapshot):
            calls.append((snapshot, 'publish'))
            return {'copied': 2}

        with patch.object(publisher, 'run_auday', side_effect=auday):
            result = publisher.sync_and_publish('official', None, publish, 'recovery')
        self.assertEqual(calls, [
            ('official', 'sync'), ('recovery', 'library'), ('current', 'publish'),
            ('official', 'index-status'), ('official', 'index'), ('official', 'index-status'),
        ])
        self.assertEqual(result['dropboxPublication']['copied'], 2)
        self.assertEqual(result['semanticIndex']['status'], 'ready')

    def test_missing_sync_or_unverified_recovery_leaves_export_untouched(self):
        def unexpected_publish(_):
            self.fail('Unverified snapshots must not be published')

        with patch.object(publisher, 'run_auday', return_value={'needsUserDecision': True}):
            result = publisher.sync_and_publish('official', None, unexpected_publish)
        self.assertEqual(result['dropboxPublication']['status'], 'waiting_for_sync')
        with patch.object(publisher, 'run_auday', side_effect=[
            {'snapshot': 'current', 'libraryStatus': 'failed'},
            {'snapshot': 'older', 'status': 'ready'},
            {'configured': False},
        ]):
            result = publisher.sync_and_publish('official', None, unexpected_publish, 'recovery')
        self.assertEqual(result['dropboxPublication']['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
