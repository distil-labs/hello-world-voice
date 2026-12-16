import importlib.util
import json
import os
import shlex
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class PrepTests(unittest.TestCase):
    def run_prep(self, mode, credentials='RECEPTIONIST_API_KEY=secret\n', cwd=None, default_env=False, python_choice='explicit'):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'empty-key').write_text('  \n')
            (p / 'null-key').write_text('{"secret": null}')
            (p / 'number-key').write_text('{"secret": 123}')
            (p / 'blank-key').write_text('{"secret": " "}')
            env_file = p / ('.demo.env' if default_env else 'env')
            env_file.write_text('RECEPTIONIST_BASELINE_MODEL=baseline\nRECEPTIONIST_SMALL_MODEL=small\nRECEPTIONIST_DEMO_KEY_NAME=demo\nRECEPTIONIST_SMALL_DEPLOYMENT_ID=deployment\nSFT_SLM=trained\n' + credentials.replace('{tmp}', str(p)))
            (p / 'distil').write_text('''#!/usr/bin/env python3
import json, os, sys
args=sys.argv[1:]; mode=os.environ['MODE']; log=os.environ['LOG']
if args[:2]==['inference-endpoint','show']:
 name=args[-1]
 if mode=='lookup' and name=='small': sys.exit(1)
 if mode=='malformed' and name=='small': print('{'); sys.exit()
 record={'unique_endpoint_name':name,'api_key_names':['demo'],'deployment_id':'deployment' if name=='small' else None,'fallback_model':None}
 if mode in ('missing', 'lookup') and name=='baseline': record['api_key_names']=[]
 if mode=='missing' and name=='small': record['api_key_names']=[]
 if mode=='mismatch' and name=='small': record['deployment_id']='wrong'
 if mode=='fallback' and name=='small': record['fallback_model']='fallback'
 if mode=='alias' and name=='baseline': record['deployment_id']='deployment'
 if mode=='alias-slm' and name=='baseline': record['deployment_id']='other-deployment'
 print(json.dumps(record))
elif args[:2]==['inference-endpoint','link-api-key']:
 open(log,'a').write('link\\n')
elif args[:2]==['deployment','show']:
 print(json.dumps({'id':args[-1],'slm_id':'wrong' if mode=='lineage' else 'trained'}))
elif args[:2]==['deployment','status']: print('{"endpoint_status":"running"}')
else: sys.exit(1)
''')
            (p / 'distil').chmod(0o755)
            (p / 'python').write_text('#!/bin/sh\ncase "$1" in */probe_demo.py) test -f "$1"; exit $?;; esac\nexec '+sys.executable+' "$@"\n')
            (p / 'python').chmod(0o755)
            script_root = ROOT
            if python_choice in ('venv', 'fallback'):
                script_root = p / 'repo'
                (script_root / 'scripts').mkdir(parents=True)
                shutil.copy(ROOT / 'scripts/prep_demo.sh', script_root / 'scripts/prep_demo.sh')
                (script_root / 'scripts/probe_demo.py').touch()
                (script_root / 'web_app.py').symlink_to(ROOT / 'web_app.py')
                (script_root / 'key.json').write_text('{"secret":"secret"}')
                (p / 'key.json').write_text('{"secret":null}')
                if python_choice == 'venv':
                    (script_root / '.venv/bin').mkdir(parents=True)
                    shutil.copy(p / 'python', script_root / '.venv/bin/python')
            if python_choice == 'fallback':
                shutil.copy(p / 'python', p / 'python3')
            env = dict(os.environ, PATH=str(p)+os.pathsep+os.environ['PATH'], MODE=mode, LOG=str(p/'log'))
            env.pop('DEMO_PYTHON', None)
            if python_choice == 'explicit': env['DEMO_PYTHON'] = str(p/'python')
            for name in list(env):
                if name.startswith('RECEPTIONIST_') or name == 'SFT_SLM': del env[name]
            args = ['bash', str(script_root/'scripts/prep_demo.sh')]
            if not default_env: args.append(str(env_file))
            result = subprocess.run(args, env=env, capture_output=True, text=True, cwd=p if default_env else cwd)
            return result, (p/'log').read_text() if (p/'log').exists() else ''

    def test_lookup_and_identity_errors_never_link(self):
        for mode in ('lookup', 'malformed', 'mismatch', 'fallback', 'lineage', 'alias', 'alias-slm'):
            with self.subTest(mode=mode):
                result, links = self.run_prep(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(links, '')

    def test_unusable_credentials_never_link(self):
        for credentials in ('', 'RECEPTIONIST_API_KEY=" "\n',
                            'RECEPTIONIST_API_KEY_FILE={tmp}/empty-key\n',
                            'RECEPTIONIST_API_KEY_FILE={tmp}/null-key\n',
                            'RECEPTIONIST_API_KEY_FILE={tmp}/number-key\n',
                            'RECEPTIONIST_API_KEY_FILE={tmp}/blank-key\n',
                            'RECEPTIONIST_API_KEY_FILE={tmp}/absent\n',
                            'RECEPTIONIST_API_KEY=secret\nRECEPTIONIST_SMALL_API_KEY_FILE={tmp}/absent\n'):
            with self.subTest(credentials=credentials):
                result, links = self.run_prep('missing', credentials)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(links, '')
                self.assertNotIn('secret', result.stderr)

    def test_missing_keys_are_linked_after_validation(self):
        result, links = self.run_prep('missing')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(links.count('link'), 2)

    def test_custom_url_and_invalid_role_never_link(self):
        for config in ('RECEPTIONIST_SMALL_BASE_URL=https://example.com/v1\n',
                       'RECEPTIONIST_SMALL_MODEL_ROLE=invalid\n',
                       'RECEPTIONIST_BACKEND=invalid\n'):
            result, links = self.run_prep('missing', 'RECEPTIONIST_API_KEY=secret\n' + config)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(links, '')

    def test_run_from_scripts_directory(self):
        result, _ = self.run_prep('ok', cwd=ROOT / 'scripts')
        self.assertEqual(result.returncode, 0, result.stderr)
        launch_lines = [line for line in result.stdout.splitlines() if line.startswith(('Launch web:', 'Launch console:', 'Switch console model:'))]
        self.assertEqual(len(launch_lines), 3)
        for line in launch_lines:
            if line:
                words = shlex.split(line.split(': ', 1)[1])
                target = next(word for word in words if word.endswith(('/web_app.py', '/livekit_agent.py')))
                self.assertTrue(Path(target).is_file())
                prefix = line.split(': ', 1)[1].split('&&', 1)[0]
                actual_cwd = subprocess.check_output(['bash', '-c', prefix + ' && pwd'], cwd=ROOT / 'scripts', text=True).strip()
                self.assertEqual(Path(actual_cwd), ROOT)

    def test_environment_pwd_expansion_uses_launch_directory(self):
        result, links = self.run_prep('missing', 'RECEPTIONIST_API_KEY_FILE="$PWD/key.json"\n', default_env=True, python_choice='fallback')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(links.count('link'), 2)

    def test_default_env_and_python_selection(self):
        for choice in ('explicit', 'venv', 'fallback'):
            with self.subTest(choice=choice):
                result, _ = self.run_prep('ok', default_env=True, python_choice=choice)
                self.assertEqual(result.returncode, 0, result.stderr)
                launch = next(line for line in result.stdout.splitlines() if line.startswith('Launch web:'))
                words = shlex.split(launch.split(': ', 1)[1])
                self.assertIn('.demo.env', Path(words[words.index('source') + 1]).name)
                python = words[words.index('--port') - 2]
                if choice == 'venv': self.assertTrue(python.endswith('/.venv/bin/python'))
                elif choice == 'fallback': self.assertEqual(python, 'python3')
                else: self.assertTrue(python.endswith('/python'))

    def test_missing_default_env_is_actionable(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(['bash', str(ROOT / 'scripts/prep_demo.sh')], cwd=tmp, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('./.demo.env', result.stderr)

    def test_adapter_override_rejected_before_links_for_openai(self):
        result, links = self.run_prep('missing', 'RECEPTIONIST_API_KEY=secret\nRECEPTIONIST_BACKEND=openai\nRECEPTIONIST_SMALL_MODEL_CLIENT=/missing/client.py\n')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('model-client overrides', result.stderr)
        self.assertEqual(links, '')

    def test_livekit_ignores_model_client_override(self):
        result, links = self.run_prep('ok', 'RECEPTIONIST_API_KEY=secret\nRECEPTIONIST_BACKEND=livekit\nRECEPTIONIST_SMALL_MODEL_CLIENT=/missing/client.py\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(links, '')

    def test_existing_links_have_no_mutation(self):
        result, links = self.run_prep('ok')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(links, '')


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('demo_probe', ROOT/'scripts/probe_demo.py')
        cls.module = importlib.util.module_from_spec(spec)
        try:
            import openai  # noqa: F401
            spec.loader.exec_module(cls.module)
        except ModuleNotFoundError as exc:
            if exc.name != 'openai':
                raise
            fake = ModuleType('openai')
            fake.OpenAI = object
            fake.AuthenticationError = type('AuthenticationError', (Exception,), {})
            with patch.dict(sys.modules, {'openai': fake}):
                spec.loader.exec_module(cls.module)

    def test_malformed_call_and_missing_reply_are_rejected(self):
        module = self.module
        env = {'RECEPTIONIST_BASELINE_MODEL':'baseline', 'RECEPTIONIST_SMALL_MODEL':'small', 'RECEPTIONIST_API_KEY':'secret'}
        message = SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(name='check_availability',arguments='bad json'),id='id')])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(finish_reason='tool_calls', message=message)]))))
        with patch.dict(os.environ, env, clear=True), patch.object(module, 'OpenAI', return_value=client):
            with self.assertRaises(json.JSONDecodeError): module.probe('BASELINE')
        message.tool_calls[0].function.arguments = '{"date":"2026-05-20","time":"19:00","party_size":2}'
        message.model_dump = lambda **kw: {'role':'assistant'}
        replies = iter([SimpleNamespace(choices=[SimpleNamespace(finish_reason='tool_calls', message=message)]),SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='', tool_calls=[]))])])
        client.chat.completions.create = lambda **kw: next(replies)
        with patch.dict(os.environ, env, clear=True), patch.object(module, 'OpenAI', return_value=client):
            with self.assertRaisesRegex(RuntimeError, 'no complete final reply'): module.probe('BASELINE')

    def test_incomplete_initial_call_never_executes_tool(self):
        from agent import tools as reservation_tools
        module = self.module
        env = {'RECEPTIONIST_BASELINE_MODEL':'baseline', 'RECEPTIONIST_SMALL_MODEL':'small', 'RECEPTIONIST_API_KEY':'secret'}
        call = SimpleNamespace(function=SimpleNamespace(name='check_availability', arguments='{"date":"2026-05-20","time":"19:00","party_size":2}'), id='id')
        for reason in ('length', 'content_filter', None):
            with self.subTest(reason=reason):
                create = unittest.mock.Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(tool_calls=[call]))]))
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
                with patch.dict(os.environ, env, clear=True), patch.object(module, 'OpenAI', return_value=client), patch.object(reservation_tools, 'check_availability') as execute:
                    with self.assertRaisesRegex(RuntimeError, 'incomplete initial'): module.probe('BASELINE')
                    execute.assert_not_called()
                    self.assertEqual(create.call_count, 1)

    def test_final_response_must_stop_without_tool_calls(self):
        module = self.module
        env = {'RECEPTIONIST_BASELINE_MODEL':'baseline', 'RECEPTIONIST_SMALL_MODEL':'small', 'RECEPTIONIST_API_KEY':'secret'}
        call = SimpleNamespace(function=SimpleNamespace(name='check_availability', arguments='{"date":"2026-05-20","time":"19:00","party_size":2}'), id='id')
        initial = SimpleNamespace(tool_calls=[call], model_dump=lambda **kw: {'role':'assistant'})
        for reason, content, calls, succeeds in [('stop', 'Available', [], True), ('length', 'Available', [], False), ('stop', 'Available', [call], False), ('stop', ' ', [], False)]:
            with self.subTest(reason=reason, content=content, calls=calls):
                replies = iter([SimpleNamespace(choices=[SimpleNamespace(finish_reason='tool_calls', message=initial)]), SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=content, tool_calls=calls))])])
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: next(replies))))
                with patch.dict(os.environ, env, clear=True), patch.object(module, 'OpenAI', return_value=client):
                    if succeeds: module.probe('BASELINE')
                    else:
                        with self.assertRaises(RuntimeError): module.probe('BASELINE')

    def test_role_overrides_set_sampling_options(self):
        module = self.module
        call = SimpleNamespace(function=SimpleNamespace(name='check_availability', arguments='{"date":"2026-05-20","time":"19:00","party_size":2}'), id='id')
        initial = SimpleNamespace(tool_calls=[call], model_dump=lambda **kw: {'role':'assistant'})
        final = SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='Available', tool_calls=[]))
        for prefix, role in [('BASELINE', 'student'), ('SMALL', 'teacher')]:
            requests = []
            def create(**kwargs):
                requests.append(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason='tool_calls', message=initial)] if len(requests) == 1 else [final])
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            env = {'RECEPTIONIST_BASELINE_MODEL':'baseline', 'RECEPTIONIST_SMALL_MODEL':'small', 'RECEPTIONIST_API_KEY':'secret', f'RECEPTIONIST_{prefix}_MODEL_ROLE':role}
            with patch.dict(os.environ, env, clear=True), patch.object(module, 'OpenAI', return_value=client):
                module.probe(prefix)
            self.assertEqual(requests[0]['temperature'], 0.7)
            if role == 'student':
                self.assertEqual(requests[0]['top_p'], 0.8)
                self.assertEqual(requests[0]['extra_body']['top_k'], 20)
                self.assertNotIn('reasoning_effort', requests[0])
            else:
                self.assertEqual(requests[0]['reasoning_effort'], 'low')
                self.assertNotIn('extra_body', requests[0])

    def test_auth_retry_activation_deadline_and_other_errors(self):
        import contextlib, io
        module = self.module
        class AuthError(Exception): pass
        for wait, error, succeed, expected_sleeps in [('1', AuthError, True, 1), ('1', AuthError, False, 26), ('0', AuthError, False, 0), ('1', ValueError, False, 0)]:
            with self.subTest(wait=wait, error=error, succeed=succeed):
                now = [0]
                sleeps = []
                attempts = [0]
                def sleep(duration):
                    sleeps.append(duration)
                    now[0] += duration
                def probe(name):
                    attempts[0] += 1
                    if succeed and attempts[0] in (2, 3): return
                    raise error()
                with patch.dict(os.environ, {'DEMO_WAIT_FOR_KEY':wait}, clear=True), patch.object(module, 'AuthenticationError', AuthError), patch.object(module, 'probe', side_effect=probe), patch.object(module.time, 'monotonic', side_effect=lambda: now[0]), patch.object(module.time, 'sleep', side_effect=sleep), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(module.main(), 0 if succeed else 1)
                self.assertEqual(len(sleeps), expected_sleeps)
                if not succeed and wait == '1' and error is AuthError:
                    self.assertEqual(now[0], 130)

    def test_errors_do_not_echo_secret(self):
        import contextlib, io
        module = self.module
        output = io.StringIO()
        with patch.object(module, 'probe', side_effect=ValueError('secret')), contextlib.redirect_stderr(output):
            self.assertEqual(module.main(), 1)
        self.assertNotIn('secret', output.getvalue())


if __name__ == '__main__': unittest.main()
