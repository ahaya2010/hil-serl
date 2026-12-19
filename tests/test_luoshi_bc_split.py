"""Fresh collection handover: deterministic splits and no frame leakage."""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prepare_split',ROOT/'scripts/luoshi_prepare_bc_split.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PrepareSplitTests(unittest.TestCase):
    def test_episode_partition_and_determinism(self):
        ids=[f'episode-{i:03d}' for i in range(30)]
        result=module.split_episodes(ids,5,5,20,42)
        self.assertEqual(result,module.split_episodes(ids[::-1],5,5,20,42))
        a,b,c=map(set,result.values())
        self.assertEqual([len(a),len(b),len(c)],[20,5,5])
        self.assertFalse(a&b or a&c or b&c)
        self.assertEqual(a|b|c,set(ids))

    def test_missing_or_duplicate_episodes_fail(self):
        for ids in (['a']*30,[str(i) for i in range(29)]):
            with self.assertRaises(ValueError):module.split_episodes(ids,5,5,20,42)


if __name__=='__main__':
    unittest.main()
