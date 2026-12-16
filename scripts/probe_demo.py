#!/usr/bin/env python3
"""Probe both configured demo models with a real reservation tool call."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from openai import AuthenticationError, OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web_app import load_api_key, preset_configs

TOOLS = json.loads((ROOT / 'agent/job_description.json').read_text())['tools']


def probe(prefix):
    config = preset_configs(argparse.Namespace(backend="openai"))[prefix.lower()]
    model = config['model']
    client = OpenAI(base_url=config['base_url'], api_key=load_api_key(config),
                    timeout=45, max_retries=0)
    options = {'model': model, 'messages': [
        {'role': 'system', 'content': 'You are a reservation assistant. Use the availability tool.'},
        {'role': 'user', 'content': 'Check availability for 2 people on 2026-05-20 at 19:00.'},
    ], 'tools': TOOLS, 'tool_choice': 'auto', 'max_tokens': 512, 'temperature': 0.7, 'parallel_tool_calls': False}
    if config['role'] == 'student':
        options['top_p'] = 0.8
        options['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}, 'top_k': 20}
    elif config['role'] == 'teacher':
        options['reasoning_effort'] = 'low'
    else:
        raise ValueError('Invalid model role')
    result = client.chat.completions.create(**options)
    choice = result.choices[0]
    if getattr(choice, 'finish_reason', None) not in ('tool_calls', 'stop'):
        raise RuntimeError('incomplete initial tool call')
    calls = choice.message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != 'check_availability':
        raise RuntimeError('expected one availability tool call')
    args = json.loads(calls[0].function.arguments)
    if any(args.get(k) != v for k, v in {'date': '2026-05-20', 'time': '19:00', 'party_size': 2}.items()):
        raise RuntimeError('unexpected availability arguments')
    from agent import tools as reservation_tools
    state = reservation_tools.init_state({'capacity_per_slot': 16, 'reservations': {}})
    tool_result = reservation_tools.check_availability(state, **args)
    if not tool_result.get('available'):
        raise RuntimeError('availability tool did not return available')
    messages = options['messages'] + [result.choices[0].message.model_dump(exclude_none=True),
        {'role': 'tool', 'tool_call_id': calls[0].id, 'content': json.dumps(tool_result)}]
    followup = client.chat.completions.create(**{**options, 'messages': messages, 'tool_choice': 'none'})
    choice = followup.choices[0]
    if (choice.finish_reason != 'stop' or choice.message.tool_calls or
            not (choice.message.content or '').strip()):
        raise RuntimeError('no complete final reply after tool result')
    print(f'{prefix.lower()}: availability arguments, tool result and final reply passed')


def main():
    failed = False
    for name in ('BASELINE', 'SMALL'):
        try:
            deadline = time.monotonic() + (65 if os.environ.get('DEMO_WAIT_FOR_KEY') == '1' else 0)
            while True:
                try:
                    probe(name)
                    break
                except AuthenticationError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(min(5, max(0, deadline - time.monotonic())))
        except Exception as exc:
            # Avoid printing exception text: providers can echo endpoint details or credentials.
            print(f'{name.lower()}: probe failed ({type(exc).__name__})', file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
