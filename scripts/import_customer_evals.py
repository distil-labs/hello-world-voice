#!/usr/bin/env python3
"""Convert customer-authored scenarios and shared rubric into rollout inputs."""
import argparse
import json
from pathlib import Path

GENERAL = ("You are role-playing the USER, not the assistant. Write one user message per turn, "
           "answer naturally, and do not call tools. When your goal is reached, or the conversation "
           "is over, reply with exactly ###STOP### and nothing else.")


def convert(source, job):
    if not isinstance(source.get('rubric'), str) or not source['rubric'].strip():
        raise ValueError('rubric must be a non-empty string')
    prompt = job['task_description']
    scenarios = source.get('scenarios')
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError('scenarios must be a non-empty list')
    result = []
    for case in scenarios:
        if not isinstance(case.get('user_goal'), str) or not case['user_goal'].strip():
            raise ValueError('each scenario needs a non-empty user_goal')
        criteria = case.get('criteria', [])
        if not isinstance(criteria, list) or not all(isinstance(c, str) and c.strip() for c in criteria):
            raise ValueError('criteria must be a list of non-empty strings')
        initial = case.get('initial_state', {})
        if not isinstance(initial, dict):
            raise ValueError('initial_state must be an object')
        item = {'user_spec': {'general_user_instructions': GENERAL,
                'task_specific_user_instructions': prompt,
                'rollout_specific_user_instructions': case['user_goal']},
                'assistant_spec': {'system_prompt': prompt}}
        if job.get('tools'):
            item['environment_spec'] = {'initial_state': initial}
        if criteria:
            item['evaluation_spec'] = {'criteria': criteria}
        if case.get('group'):
            item['metadata'] = {'source': 'customer', 'group': case['group']}
        result.append(item)
    updated = dict(job)
    updated['llm_as_a_judge_instructions'] = source['rubric']
    return result, updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('customer_json', type=Path)
    parser.add_argument('job_description', type=Path)
    parser.add_argument('output_dir', type=Path, help='new or empty directory for review')
    args = parser.parse_args()
    scenarios, job = convert(json.loads(args.customer_json.read_text()), json.loads(args.job_description.read_text()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error('output directory must be empty')
    (args.output_dir / 'test_rollout_specs.jsonl').write_text(''.join(json.dumps(s, ensure_ascii=False) + '\n' for s in scenarios))
    (args.output_dir / 'job_description.json').write_text(json.dumps(job, indent=2, ensure_ascii=False) + '\n')
    print(f'Wrote {len(scenarios)} scenarios and the customer rubric for review in {args.output_dir}')

if __name__ == '__main__':
    main()
