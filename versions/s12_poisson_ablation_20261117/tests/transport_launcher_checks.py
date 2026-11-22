#!/usr/bin/env python3
"""Admission checks use fixtures and must never start a CUDA process."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import launch_s12_reparam as launcher


class LauncherChecks(unittest.TestCase):
    def row(self,**kw):
        row=dict(index=0,uuid='GPU-fixture',name='fixture',total_mib=81920,
                 free_mib=81000,utilization=0,has_compute_process=False,idle=True)
        row.update(kw);row['idle']=launcher.is_idle(row)
        return row

    def test_process_utilization_and_resident_memory_each_prevent_admission(self):
        self.assertTrue(self.row()['idle'])
        for kw in (dict(has_compute_process=True),dict(utilization=12),dict(free_mib=40000)):
            self.assertFalse(self.row(**kw)['idle'])

    def test_busy_cuda_check_launches_nothing(self):
        imports=dict(model_file='fixture',trainer_file='fixture',source_files=[])
        with patch.object(sys,'argv',['launcher','--cuda-check']),patch.object(launcher,'import_receipt',return_value=imports),\
                patch.object(launcher,'inventory',return_value=[self.row(has_compute_process=True)]),\
                patch.object(launcher.subprocess,'Popen') as child:
            with self.assertRaisesRegex(SystemExit,'No idle GPU'):launcher.main()
            child.assert_not_called()

    def test_check_only_records_no_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'receipt.json'
            imports=dict(model_file='fixture',trainer_file='fixture',source_files=[])
            with patch.object(sys,'argv',['launcher','--check-only','--receipt',str(output)]),\
                    patch.object(launcher,'import_receipt',return_value=imports),\
                    patch.object(launcher,'inventory',return_value=[self.row(has_compute_process=True)]),\
                    patch.object(launcher.subprocess,'Popen') as child,contextlib.redirect_stdout(io.StringIO()):
                launcher.main();child.assert_not_called()
            data=json.loads(output.read_text())
            self.assertFalse(data['formal_training_started'])
            self.assertFalse(data['cuda_check_started'])
            self.assertFalse(data['idle_gpu_available'])


if __name__=='__main__':unittest.main(verbosity=2)
