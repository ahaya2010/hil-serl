"""Auxiliary BC must not promote policy actions or held-out episodes."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from luoshi_env.bc_reference_data import load_reviewed_interventions
from luoshi_env.episodes import digest


class ReferenceTests(unittest.TestCase):
    def test_filter_and_audit(self):
        task = {'test': 'contract'}
        split = dict(online_train=['success', 'failure', 'protected'], online_validation=['held'],
                     demo_validation=[], demo_test=[],
                     commit_sha256={s: 'hash' for s in ('success', 'failure', 'protected')})
        labels = dict(contract_sha256=digest(task), episodes={s: dict(
            outcome='failure' if s == 'failure' else 'success', commit_sha256='hash')
            for s in ('success', 'failure', 'protected')})
        rows = [dict(infos=dict(action_source=source, takeover_id=takeover, step=i))
                for i, (source, takeover) in enumerate([('human', 1), ('policy', 1), ('human', 0)])]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); metadata=root/'metadata.json'; manifest=root/'manifest.json'
            metadata.write_text(json.dumps(dict(contract=task, training_data=split)))
            manifest.write_text('{}')
            with patch('luoshi_env.bc_reference_data.load_human_manifest', return_value=labels), \
                 patch('luoshi_env.bc_reference_data.load_rows', return_value=({'final': {'outcome': 'success'}}, rows)) as read, \
                 patch('luoshi_env.bc_reference_data.prepare_rows', return_value=rows):
                selected, audit = load_reviewed_interventions(metadata, manifest, root, task, ['protected'])
            self.assertEqual(selected, rows[:1])
            self.assertEqual(read.call_count, 1)
            self.assertEqual(audit['episodes'][0]['selected_steps'], [0])
            self.assertEqual(set(audit['excluded']), {'failure', 'protected'})


if __name__ == '__main__':
    unittest.main()
