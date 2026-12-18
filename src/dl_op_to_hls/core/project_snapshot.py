"""Read-only view of the immutable source selected for a DAG reader."""
from copy import deepcopy


class ProjectSnapshot:
    def __init__(self, workspace, revision, proof):
        self.workspace = workspace
        self.contract = workspace.contract
        self.root = workspace.root
        self.git = None
        self.source_dir = self.root / 'revisions' / revision / 'src'
        self._revision = revision
        if (proof['revision'] != revision or proof['source_hashes'] != workspace.snapshot_hashes(revision)):
            raise ValueError('Reader evidence does not match the pinned source')
        self._proof = deepcopy(proof)

    def revision(self):
        return self._revision

    def accept(self):
        if self.workspace.snapshot_hashes(self._revision) != self._proof['source_hashes']:
            raise ValueError('Pinned reader source was modified')
        return deepcopy(self._proof)

    def inspect(self):
        hashes = self.workspace.snapshot_hashes(self._revision)
        request = self.contract['request']
        return {'status': 'success', 'revision': self._revision,
                'files': [{'path': name, 'sha256': value, 'editable': False,
                           'lines': len((self.source_dir / name).read_text(encoding='utf-8').splitlines())}
                          for name, value in hashes.items()],
                'top': request['top'], 'part': request['part'], 'clock_period': request['clock_period'],
                'limits': self.contract['limits'],
                'acceptance_contract': request.get('compiled_requirements') or {'scope': 'legacy_limits_only'}}

    def read(self, path, start=1, end=400):
        from .project_workspace import file_hash, read_source_range
        expected = self.workspace.snapshot_hashes(self._revision)
        if path not in expected:
            raise ValueError('Source is outside the assigned snapshot allowlist')
        source = self.source_dir / path
        result = read_source_range(source, path, start, end)
        if result['sha256'] != expected[path] or file_hash(source) != expected[path]:
            raise ValueError('Pinned source changed while reading')
        return result
