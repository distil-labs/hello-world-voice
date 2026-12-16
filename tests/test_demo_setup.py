import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DemoSetupTests(unittest.TestCase):
    def test_lookup_rejects_masked_disambiguation_and_groups_country_codes(self):
        for path, init in ((ROOT / "agent/tools.py", "init_state"), (ROOT / "demo_setup/starter/reservation_service.py", "make_store")):
            spec = importlib.util.spec_from_file_location("lookup_regression", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            record = {"guest_name": "Alex Rivera", "date": "2026-05-16", "time": "19:00", "party_size": 2}
            state = getattr(module, init)({"reservations": [{**record, "confirmation_id": "VB-1", "phone": "+1-***-555-0142"}, {**record, "confirmation_id": "VB-2", "phone": "212-555-0199"}]})
            result = module.lookup_reservation(state, guest_name="Alex", phone="415-555-0142")
            self.assertEqual(result["error"], "not_found")
            self.assertNotIn("reservations", result)
            self.assertEqual(module.lookup_reservation(state, confirmation_id="VB-1")["reservations"][0]["confirmation_id"], "VB-1")
            state = getattr(module, init)({"reservations": [{**record, "confirmation_id": "VB-1", "phone": "415-555-0142"}, {**record, "confirmation_id": "VB-2", "phone": "+1 415 555 0142"}, {**record, "confirmation_id": "VB-3", "phone": "212-555-0142"}]})
            result = module.lookup_reservation(state, guest_name="Alex Rivera", phone="415-555-0142")
            self.assertEqual({r["confirmation_id"] for r in result["reservations"]}, {"VB-1", "VB-2"})

    def test_fixture_identity_and_validation_in_both_services(self):
        for path, init in ((ROOT / 'agent/tools.py', 'init_state'),
                           (ROOT / 'demo_setup/starter/reservation_service.py', 'make_store')):
            spec = importlib.util.spec_from_file_location('identity_service', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            build = getattr(module, init)
            base = {'guest_name': 'Alex', 'phone': '555-0142', 'date': '2026-05-16',
                    'time': '19:00', 'party_size': 2}
            records = [dict(base, confirmation_id=' vb-1000 '), dict(base, confirmation_id=' ')]
            state = build({'reservations': records})
            self.assertEqual(set(state['reservations']), {'VB-1000', 'VB-1001'})
            for cid in state['reservations']:
                self.assertEqual(module.lookup_reservation(state, confirmation_id=cid)['reservations'][0]['confirmation_id'], cid)
            with self.assertRaises(ValueError):
                build({'reservations': [dict(base, confirmation_id=' vb-1000 '), dict(base, confirmation_id='VB-1000')]})
            for size in (-2, 0, 1.5, True):
                with self.subTest(path=path, size=size), self.assertRaises(ValueError):
                    build({'reservations': [dict(base, party_size=size)]})
            state = build({'capacity_per_slot': 10, 'reservations': [dict(base, party_size=10)]})
            self.assertFalse(module.check_availability(state, '2026-05-16', '19:00', 1)['available'])
            for phone in ('', 'unknown', '***-0142'):
                state = build({'reservations': [dict(base, phone=phone), dict(base, phone=phone)]})
                result = module.lookup_reservation(state, guest_name='Alex')
                self.assertEqual(result['error'], 'ambiguous_lookup')
                self.assertNotIn('reservations', result)
            state = build({'reservations': [base, base]})
            self.assertEqual(len(module.lookup_reservation(state, guest_name='Alex')['reservations']), 2)
            state = build({'reservations': [dict(base, phone='212-555-0142')]})
            self.assertEqual(module.create_reservation(state, 'Alex', '+1-555-0142', '2026-05-16', '19:00', 2)['error'], 'duplicate_reservation')
            state = build({'reservations': [dict(base, confirmation_id='VB-1000'),
                                              dict(base, confirmation_id='VB-1001', phone='212-555-0142', time='20:00')]})
            self.assertEqual(module.modify_reservation(state, 'VB-1000', '+1-555-0142', 'reschedule', new_time='20:00')['error'], 'duplicate_reservation')
            state = build({'reservations': [dict(base, phone='212-555-0142')]})
            self.assertIn('confirmation_id', module.create_reservation(state, 'Alex', '415-555-0142', '2026-05-16', '19:00', 2))

    def test_fixture_phone_and_alternate_dates_in_both_services(self):
        import copy
        for path, init in ((ROOT / 'agent/tools.py', 'init_state'),
                           (ROOT / 'demo_setup/starter/reservation_service.py', 'make_store')):
            spec = importlib.util.spec_from_file_location('fixture_service', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for bad_phone in (None, '', 'unknown', '123', '***-0142'):
                with self.subTest(path=path, phone=bad_phone):
                    record = {'confirmation_id': 'VB-1001', 'guest_name': 'Alex',
                              'date': '20260516', 'time': '19:00', 'party_size': 2}
                    if bad_phone is not None:
                        record['phone'] = bad_phone
                    state = getattr(module, init)({'reservations': [record]})
                    before = copy.deepcopy(state)
                    for action in ('cancel', 'reschedule', 'update_notes'):
                        result = module.modify_reservation(state, 'VB-1001', '555-0142', action,
                                                           new_time='20:00', new_notes='changed')
                        self.assertEqual(result['error'], 'phone_unverifiable')
                        self.assertEqual(state, before)
            record = {'confirmation_id': 'VB-1001', 'guest_name': 'Alex', 'phone': '555-0142',
                      'date': '20260516', 'time': '19:00', 'party_size': 8}
            state = getattr(module, init)({'capacity_per_slot': 8, 'reservations': [record]})
            self.assertFalse(module.check_availability(state, '2026-05-16', '19:00', 1)['available'])
            self.assertEqual(module.create_reservation(state, 'Alex', '555-0142', '2026-05-16', '19:00', 1)['error'], 'duplicate_reservation')
            self.assertEqual(module.create_reservation(state, 'Other', '555-0199', '20260516', '19:00', 1)['error'], 'slot_full')
            self.assertEqual(state['reservations']['VB-1001']['date'], '2026-05-16')
            open_state = getattr(module, init)({})
            created = module.create_reservation(open_state, 'Alex', '555-0142', '20260516', '19:00', 2)
            self.assertEqual(created['date'], '2026-05-16')
            self.assertEqual(module.create_reservation(open_state, 'Alex', '555-0142', '2026-05-16', '19:00', 2)['error'], 'duplicate_reservation')

    def test_phone_verification_and_duplicate_reschedule_in_both_services(self):
        import copy
        for path, init in ((ROOT / 'agent/tools.py', 'init_state'),
                           (ROOT / 'demo_setup/starter/reservation_service.py', 'make_store')):
            spec = importlib.util.spec_from_file_location('phone_service', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            records = [
                {'confirmation_id': 'VB-1001', 'guest_name': 'Alex', 'phone': '415-555-0142',
                 'date': '2026-05-16', 'time': '19:00', 'party_size': 2},
                {'confirmation_id': 'VB-1002', 'guest_name': 'Alex', 'phone': '+1 415 555 0142',
                 'date': '2026-05-16', 'time': '20:00', 'party_size': 2},
            ]
            state = getattr(module, init)({'reservations': records})
            before = copy.deepcopy(state)
            self.assertEqual(module.modify_reservation(state, 'VB-1001', '555-0142', 'cancel')['error'], 'phone_mismatch')
            self.assertEqual(state, before)
            self.assertEqual(module.create_reservation(state, 'Alex', '555-***-0142', '2026-05-17', '19:00', 2)['error'][:13], 'Invalid phone')
            self.assertEqual(state, before)
            self.assertEqual(module.modify_reservation(state, 'VB-1001', '+1 (415) 555-0142 ext 9', 'reschedule', new_time='20:00')['error'], 'duplicate_reservation')
            self.assertEqual(state, before)
            self.assertEqual(module.modify_reservation(state, 'VB-1001', '+1 (415) 555-0142 ext 9', 'reschedule', new_party_size=3)['status'], 'rescheduled')
            short = getattr(module, init)({'reservations': [{**records[0], 'phone': '555-0142'}]})
            self.assertEqual(module.modify_reservation(short, 'VB-1001', '415-555-0142', 'cancel')['status'], 'cancelled')

    def test_seed_ids_phone_privacy_and_formats_in_both_services(self):
        import copy
        for path, init in ((ROOT / 'agent/tools.py', 'init_state'),
                           (ROOT / 'demo_setup/starter/reservation_service.py', 'make_store')):
            spec = importlib.util.spec_from_file_location('regression_service', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            make = getattr(module, init)
            state = make({'reservations': [{}, {'confirmation_id': 'VB-1000'}, {}]})
            self.assertEqual(set(state['reservations']), {'VB-1000', 'VB-1001', 'VB-1002'})
            with self.assertRaises(ValueError):
                make({'reservations': [{'confirmation_id': 'vb-1'}, {'confirmation_id': 'VB-1'}]})
            records = [
                {'confirmation_id': 'VB-1', 'guest_name': 'Alex', 'phone': '555-0142', 'date': '2026-05-16', 'time': '19:00'},
                {'confirmation_id': 'VB-2', 'guest_name': 'Other', 'phone': '212-555-0142', 'date': '2026-05-16', 'time': '20:00'},
            ]
            state = make({'reservations': records})
            before = copy.deepcopy(state)
            duplicate = module.modify_reservation(state, 'VB-1', '555-0142', 'reschedule', new_time='20:00')
            self.assertEqual(duplicate['error'], 'duplicate_reservation')
            self.assertNotIn('VB-2', str(duplicate))
            self.assertNotIn('Other', str(duplicate))
            created = module.create_reservation(state, 'Alex', '555-0142', '2026-05-16', '20:00', 2)
            self.assertEqual(created['error'], 'duplicate_reservation')
            self.assertNotIn('VB-2', str(created))
            self.assertEqual(state, before)
            self.assertEqual(module.modify_reservation(state, 'VB-1', '415-555-0142', 'reschedule', new_time='20:00')['status'], 'rescheduled')
            for phone in ('XXX-XXX-0142', '555-XXX-0142', '555-0142xXXX'):
                fresh = make({})
                self.assertIn('Invalid phone', module.create_reservation(fresh, 'Alex', phone, '2026-05-16', '19:00', 2)['error'])
                self.assertFalse(fresh['reservations'])
            for phone in ('+1 (415) 555-0142 ext. 9', '415.555.0142 x9', '555-0142 extension 12'):
                self.assertEqual(module.create_reservation(make({}), 'Alex', phone, '2026-05-16', '19:00', 2)['status'], 'confirmed')

    def test_import_preserves_customer_content_and_schema(self):
        customer = json.loads((ROOT / 'demo_setup/customer_evals.json').read_text())
        original = json.loads((ROOT / 'agent/job_description.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'converted'
            subprocess.run([sys.executable, str(ROOT / 'scripts/import_customer_evals.py'),
                            str(ROOT / 'demo_setup/customer_evals.json'),
                            str(ROOT / 'agent/job_description.json'), str(out)], check=True, capture_output=True)
            row = json.loads((out / 'test_rollout_specs.jsonl').read_text())
            job = json.loads((out / 'job_description.json').read_text())
            case = customer['scenarios'][0]
            self.assertEqual(row['user_spec']['rollout_specific_user_instructions'], case['user_goal'])
            self.assertEqual(row['environment_spec']['initial_state'], case['initial_state'])
            self.assertEqual(row['evaluation_spec']['criteria'], case['criteria'])
            self.assertIn('###STOP###', row['user_spec']['general_user_instructions'])
            self.assertEqual(job['llm_as_a_judge_instructions'], customer['rubric'])
            self.assertEqual(job['tools'], original['tools'])
            spec = importlib.util.spec_from_file_location('setup_tools', ROOT / 'agent/tools.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            json.dumps(module.init_state(row['environment_spec']['initial_state']))

    def test_recorded_walkthrough_displays_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            scratch = Path(temp)
            subprocess.run([str(ROOT / 'scripts/replay_setup.sh'), temp], check=True, capture_output=True)
            (scratch / 'agent').mkdir()
            for name in ('tools.py', 'job_description.json', 'config.yaml', 'test_rollout_specs.jsonl'):
                (scratch / 'agent' / name).write_text('generated ' + name + '\n')
            subprocess.run([str(ROOT / 'scripts/replay_setup.sh'), '--capture', temp], check=True, capture_output=True)
            result = subprocess.run([str(ROOT / 'scripts/replay_setup.sh'), '--walkthrough', temp],
                                    check=True, capture_output=True, text=True)
            self.assertIn('Recorded rehearsal', result.stdout)
            self.assertIn('agent/tools.py', result.stdout)
            self.assertIn('+generated tools.py', result.stdout)

    def test_replay_starts_clean_and_refuses_existing_data(self):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([str(ROOT / 'scripts/replay_setup.sh'), temp], check=True, capture_output=True)
            self.assertTrue((Path(temp) / 'reservation_service.py').exists())
            self.assertFalse((Path(temp) / 'agent').exists())
            rerun = subprocess.run([str(ROOT / 'scripts/replay_setup.sh'), temp], capture_output=True)
            self.assertNotEqual(rerun.returncode, 0)


if __name__ == '__main__':
    unittest.main()
