"""Receipt output enumeration: tasks of one stage write under one shared parent while another task builds its receipt."""
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / 'pipeline'))
sys.path.insert(0, str(PACKAGE))
import receipt_outputs as ro  # noqa: E402


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy_listing(root, parent):
    """The enumeration before every file below the declared parent, whatever its name."""
    return {str(f.relative_to(root)): dict(bytes=f.stat().st_size, sha256=digest(f)) for f in sorted(parent.rglob('*')) if f.is_file()}


def legacy_verify(root, receipt):
    """The prerequisite check in its earlier form."""
    for relative, output in json.loads(Path(receipt).read_text()).get('outputs', {}).items():
        generated = Path(root) / relative
        if not generated.is_file() or digest(generated) != output['sha256']:
            raise RuntimeError('Prerequisite output hash changed: ' + str(generated))


def rooted_for(root):
    return lambda target: root / target.replace(':', '/', 1)


def writer(parent, month, rounds, ready):
    """A sibling D task: stage a hidden temporary file, then rename it, repeatedly."""
    out = Path(parent) / month
    out.mkdir(parents=True, exist_ok=True)
    ready.set()
    for k in range(rounds):
        time.sleep(0.0005)
        for name in ('spot.parquet', 'perp.parquet'):
            temporary = out / ('.' + name + '.' + str(os.getpid()) + '.' + uuid.uuid4().hex + '.tmp')
            temporary.write_bytes(os.urandom(4096))
            temporary.replace(out / name)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.prices = self.root / 'data/derived/all_months_v1/prices'
        self.prices.mkdir(parents=True)
        self.rooted = rooted_for(self.root)

    def make(self, month, names=('spot.parquet', 'perp.parquet', 'manifest.json')):
        for name in names:
            path = self.prices / month / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(month + name)

    def d_task(self, month):
        return dict(stage='D', payload=dict(stage='D', month=month), parents=['data:derived/all_months_v1/prices'])


class StagingPredicate(unittest.TestCase):
    def test_every_owner_staging_pattern_is_recognised(self):
        for name in ['x/2020-02/.perp.parquet.7.e4071ff81a4d412f97c97d312780aee2.tmp', 'x/.table.csv.a1b2c3.partial', 'x/.table.csv.a1b2c3.tmp',
                     'x/.2021-01.parquet.tmp', 'x/2021-01.parquet.tmp', 'x/acceptance.json.tmp', 'x/receipt.tmp.4242', 'x/raw.zip.part',
                     'x/lags_v4_stage_' + 'ab' * 16 + '/2020-01/f.parquet']:
            self.assertTrue(ro.is_staging(name), name)

    def test_real_outputs_are_not_staging(self):
        for name in ['x/perp.parquet', 'x/2020-01/manifest.json', 'x/result.tmp', 'x/.hidden.csv', 'x/spot_2020-01_daily.csv', 'x/lags_v4/2020-01.parquet']:
            self.assertFalse(ro.is_staging(name), name)


class OwnFilesOnly(Base):
    def test_old_enumeration_records_a_siblings_staging_file_and_fails_later(self):
        """Reproduction of the sibling's temporary file vanishes after the receipt was built."""
        self.make('2020-01'); self.make('2020-02')
        sibling = self.prices / '2020-02' / ('.perp.parquet.7.' + uuid.uuid4().hex + '.tmp')
        sibling.write_bytes(b'in flight')
        old = {k: v for k, v in legacy_listing(self.root, self.prices).items() if '2020-01' not in k}
        self.assertIn(str(sibling.relative_to(self.root)), old)
        receipt = self.root / 'D.0.0.json'
        receipt.write_text(json.dumps(dict(outputs=old)))
        sibling.unlink()  # the sibling renamed or removed it seconds later
        with self.assertRaisesRegex(RuntimeError, 'hash changed: .*perp.parquet.7'):
            legacy_verify(self.root, receipt)
        ro.verify_prerequisites(self.root, [receipt], digest)  # the fix: staging entries are not products

    def test_new_receipt_lists_only_the_tasks_own_final_files(self):
        self.make('2020-01'); self.make('2020-02')
        (self.prices / '2020-02' / ('.perp.parquet.7.' + uuid.uuid4().hex + '.tmp')).write_bytes(b'x')
        (self.prices / '2020-01' / '.manifest.json.9.abc.tmp').write_bytes(b'own staging leftover')
        outputs = ro.collect_outputs(self.d_task('2020-01'), self.root, self.rooted, digest)
        self.assertEqual(sorted(Path(k).name for k in outputs), ['manifest.json', 'perp.parquet', 'spot.parquet'])
        self.assertTrue(all('2020-01' in k for k in outputs))

    def test_market_month_tasks_list_only_their_market(self):
        parent = self.root / 'data/derived/full_trade_audit_v1'
        parent.mkdir(parents=True)
        for market in ('spot', 'perp'):
            for month in ('2020-01', '2020-02'):
                (parent / f'{market}_{month}_daily.csv').write_text(market + month)
        task = dict(stage='DA', payload=dict(stage='DA', month='2020-01', market='perp'), parents=['data:derived/full_trade_audit_v1'])
        outputs = ro.collect_outputs(task, self.root, self.rooted, digest)
        self.assertEqual([Path(k).name for k in outputs], ['perp_2020-01_daily.csv'])

    def test_scoped_task_without_any_own_file_fails(self):
        self.make('2020-02')
        with self.assertRaisesRegex(FileNotFoundError, '2020-01'):
            ro.collect_outputs(self.d_task('2020-01'), self.root, self.rooted, digest)

    def test_declared_output_must_exist(self):
        task = dict(stage='G', outputs=['data:derived/missing.parquet'])
        with self.assertRaisesRegex(FileNotFoundError, 'Declared task output absent'):
            ro.collect_outputs(task, self.root, self.rooted, digest)

    def test_declared_directory_skips_staging_names(self):
        directory = self.root / 'data/derived/gm'
        directory.mkdir(parents=True)
        (directory / 'a.csv').write_text('a')
        (directory / '.a.csv.1.partial').write_text('half')
        (directory / 'b.parquet.tmp').write_text('half')
        task = dict(stage='GM', outputs=['data:derived/gm'])
        self.assertEqual([Path(k).name for k in ro.collect_outputs(task, self.root, self.rooted, digest)], ['a.csv'])

    def test_unscoped_listing_skips_a_file_a_sibling_is_still_writing(self):
        directory = self.root / 'data/derived/h13'
        directory.mkdir(parents=True)
        (directory / 'done.csv').write_text('done')
        busy = directory / 'busy.csv'
        busy.write_text('a')

        def racing_digest(path):
            if Path(path) == busy:
                busy.write_text('a much longer content now')  # a sibling appends while the receipt hashes it
            return digest(path)

        task = dict(stage='H13', parents=['data:derived/h13'])
        outputs = ro.collect_outputs(task, self.root, self.rooted, racing_digest)
        self.assertEqual([Path(k).name for k in outputs], ['done.csv'])


class Verification(Base):
    def receipt(self, name, outputs):
        path = self.root / name
        path.write_text(json.dumps(dict(outputs=outputs)))
        return path

    def entry(self, relative):
        file = self.root / relative
        return dict(bytes=file.stat().st_size, sha256=digest(file))

    def test_old_receipt_with_a_vanished_hidden_staging_file_is_accepted(self):
        self.make('2020-01')
        good = 'data/derived/all_months_v1/prices/2020-01/perp.parquet'
        gone = 'data/derived/all_months_v1/prices/2020-02/.perp.parquet.7.e4071ff81a4d412f97c97d312780aee2.tmp'
        receipt = self.receipt('D.0.0.json', {good: self.entry(good), gone: dict(bytes=4096, sha256='0' * 64)})
        ro.verify_prerequisites(self.root, [receipt], digest)

    def test_a_missing_final_output_is_never_tolerated(self):
        self.make('2020-01')
        good = 'data/derived/all_months_v1/prices/2020-01/perp.parquet'
        receipt = self.receipt('D.0.0.json', {good: self.entry(good)})
        (self.root / good).unlink()
        with self.assertRaisesRegex(RuntimeError, 'Prerequisite output hash changed'):
            ro.verify_prerequisites(self.root, [receipt], digest)

    def test_a_changed_final_output_is_never_tolerated(self):
        self.make('2020-01')
        good = 'data/derived/all_months_v1/prices/2020-01/perp.parquet'
        receipt = self.receipt('D.0.0.json', {good: self.entry(good)})
        (self.root / good).write_text('tampered')
        with self.assertRaisesRegex(RuntimeError, 'Prerequisite output hash changed'):
            ro.verify_prerequisites(self.root, [receipt], digest)

    def test_shared_file_rewritten_by_a_later_task_matches_one_recorded_version(self):
        shared = 'results/tables/summary.csv'
        (self.root / 'results/tables').mkdir(parents=True)
        (self.root / shared).write_text('v1')
        first = self.receipt('S.0.0.json', {shared: self.entry(shared)})
        (self.root / shared).write_text('version two')
        second = self.receipt('S.1.0.json', {shared: self.entry(shared)})
        ro.verify_prerequisites(self.root, [first, second], digest)
        (self.root / shared).write_text('third, unrecorded')
        with self.assertRaisesRegex(RuntimeError, 'hash changed'):
            ro.verify_prerequisites(self.root, [first, second], digest)

    def test_each_file_is_hashed_once(self):
        shared = 'results/tables/summary.csv'
        (self.root / 'results/tables').mkdir(parents=True)
        (self.root / shared).write_text('v1')
        receipts = [self.receipt(f'S.{k}.0.json', {shared: self.entry(shared)}) for k in range(5)]
        calls = []
        ro.verify_prerequisites(self.root, receipts, lambda p: calls.append(p) or digest(p))
        self.assertEqual(len(calls), 1)


class RealProcesses(Base):
    """Several processes stage and rename files under one parent while another task builds and later verifies its receipt."""

    def test_receipts_built_during_the_writing_never_fail_verification(self):
        context = multiprocessing.get_context('fork')
        events = [context.Event() for _ in range(6)]
        processes = [context.Process(target=writer, args=(str(self.prices), f'2020-{k + 2:02d}', 1500, events[k])) for k in range(6)]
        for process in processes:
            process.start()
        for event in events:
            self.assertTrue(event.wait(30))
        self.make('2020-01')
        receipts, legacy_hits = [], 0
        try:
            n = -1
            while n < 15 or any(p.is_alive() for p in processes):
                n += 1
                if n > 400:
                    break
                new = ro.collect_outputs(self.d_task('2020-01'), self.root, self.rooted, digest)
                self.assertTrue(all('2020-01' in k and not ro.is_staging(k) for k in new))
                path = self.root / f'D.0.{n}.json'
                path.write_text(json.dumps(dict(outputs=new)))
                receipts.append(path)
                seen = [f for f in self.prices.rglob('*') if f.is_file()]
                legacy_hits += any(ro.is_staging(str(f.relative_to(self.root))) for f in seen)
        finally:
            for process in processes:
                process.join(60)
        ro.verify_prerequisites(self.root, receipts, digest)
        self.assertGreater(len(receipts), 15)
        self.assertGreater(legacy_hits, 0, 'the writers never overlapped the old listing; the test did not exercise the race')
        # The old enumeration usually records a staging file here; the assertion above holds regardless.
        print('legacy listings that recorded a sibling staging file:', legacy_hits, file=sys.stderr)


if __name__ == '__main__':
    unittest.main()
