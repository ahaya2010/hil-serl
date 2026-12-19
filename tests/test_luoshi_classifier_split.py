import copy
import unittest

from luoshi_env.classifier_split import frozen_classifier_split


class FrozenSplitTests(unittest.TestCase):
    def setUp(self):
        self.entries = [dict(episode_id=eid, commit_sha256=eid+'hash', ranges=[
            dict(start=0, end=1, label='not_inserted'),
            dict(start=1, end=2, label='inserted')]) for eid in ('a', 'b', 'c')]
        self.manifest = dict(schema='luoshi-classifier-fixed-split-v1',
                             groups=dict(train=['b', 'a'], test=['c']),
                             commit_sha256={e['episode_id']: e['commit_sha256'] for e in self.entries})

    def test_exact_membership_and_order(self):
        result = frozen_classifier_split(self.entries, self.manifest)
        self.assertEqual([e['episode_id'] for e in result['train']], ['b', 'a'])
        self.assertEqual([e['episode_id'] for e in result['test']], ['c'])

    def test_reject_leakage_missing_extra_stale_or_empty(self):
        for field, value in [('groups', dict(train=['a', 'b'], test=['a', 'c'])),
                             ('groups', dict(train=['a'], test=['c'])),
                             ('groups', dict(train=['a', 'b'], test=['c', 'd'])),
                             ('groups', dict(train=['a', 'b', 'c'], test=[])),
                             ('commit_sha256', {'a': 'changed', 'b': 'bhash', 'c': 'chash'})]:
            with self.subTest(value=value):
                changed = copy.deepcopy(self.manifest)
                changed[field] = value
                with self.assertRaises(ValueError):
                    frozen_classifier_split(self.entries, changed)

    def test_reject_single_class_test(self):
        self.entries[2]['ranges'] = self.entries[2]['ranges'][:1]
        with self.assertRaises(ValueError):
            frozen_classifier_split(self.entries, self.manifest)


if __name__ == '__main__':
    unittest.main()
