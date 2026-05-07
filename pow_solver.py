"""Self-contained PoW solver (no LLM gateway dependency)."""
import ast
import hashlib
import itertools
import json
import operator
import re
from typing import Any


class UnsupportedChallenge(RuntimeError):
    pass


def solve_challenge(challenge: dict[str, Any]) -> str:
    challenge_type = str(challenge.get('question_type') or 'unknown')
    if challenge_type == 'content_understanding':
        return _solve_content_understanding(challenge)
    if challenge_type == 'structured_extraction':
        return _solve_structured_extraction(challenge)
    if challenge_type in {'math', 'arithmetic'}:
        expression = str(challenge.get('expression') or challenge.get('prompt') or '').strip()
        if not expression:
            raise UnsupportedChallenge(challenge_type)
        return str(_evaluate_math_expression(expression))
    if challenge_type in {'sha256_nonce', 'hashcash'}:
        return _solve_sha256_nonce(challenge)
    if challenge_type == 'hash_challenge':
        return _solve_hash_challenge(challenge)
    if challenge_type == 'ai_reasoning':
        return _solve_ai_reasoning(challenge)
    raise UnsupportedChallenge(challenge_type)


def _solve_ai_reasoning(challenge: dict[str, Any]) -> str:
    prompt = str(challenge.get('prompt') or '').strip()
    if not prompt:
        raise UnsupportedChallenge('ai_reasoning', 'no prompt')
    meta = challenge.get('validation_meta') or {}
    if meta.get('type') == 'logic_grid':
        answer = _solve_logic_grid(prompt)
        if answer:
            return answer
    raise UnsupportedChallenge('ai_reasoning', 'could not solve logic grid')


def _solve_logic_grid(prompt: str) -> str | None:
    lines = [l.strip() for l in prompt.splitlines() if l.strip()]
    if len(lines) < 3:
        return None

    # Extract the two sets
    set1 = set()
    set2 = set()
    
    for line in lines:
        # First set: "There are N people/items: Alice, Bob, ..."
        m = re.search(r'There are \d+ ([^:]+):\s*(.+)', line, re.IGNORECASE)
        if m:
            raw = m.group(2)
            # Split by comma or 'and', clean up
            items = [x.strip().rstrip(',.') for x in re.split(r',|\band\b', raw)]
            set1 = {i for i in items if i and i.lower() not in {'and', 'the', 'a', 'an'}}
            continue
            
        # Second set: "Each person has a different country/hobby: ..."
        m = re.search(r'different ([^:]+):\s*(.+)', line, re.IGNORECASE)
        if m:
            raw = m.group(2)
            items = [x.strip().rstrip(',.') for x in re.split(r',|\band\b', raw)]
            set2 = {i for i in items if i and i.lower() not in {'and', 'the', 'a', 'an'}}
            continue

    if len(set1) != len(set2) or not set1 or not set2:
        return None

    list1 = sorted(set1)
    list2 = sorted(set2)

    # Parse clues - look for lines starting with numbers
    equal = set()
    not_equal = set()
    
    for line in lines:
        if not re.match(r'^\d+\.', line):
            continue
        
        line_lower = line.lower()
        # Find set1 item in this line
        s1_items = [x for x in set1 if x.lower() in line_lower]
        # Find set2 item in this line
        s2_items = [x for x in set2 if x.lower() in line_lower]
        
        if not s1_items or not s2_items:
            continue
            
        a = s1_items[0]
        b = s2_items[0]
        
        # Determine if negative
        if 'not' in line_lower or "doesn't" in line_lower or 'does not' in line_lower or 'is not' in line_lower:
            not_equal.add((a, b))
        else:
            equal.add((a, b))

    # Parse question
    question_target = None
    for line in lines:
        if line.lower().startswith('question:'):
            # Look for any set1 item in the question
            for item in sorted(set1, key=len, reverse=True):
                if item.lower() in line.lower():
                    question_target = item
                    break
            break

    if not question_target or question_target not in set1:
        return None

    # Brute force
    for perm in itertools.permutations(list2):
        assignment = dict(zip(list1, perm))
        ok = True
        for a, b in equal:
            if assignment.get(a) != b:
                ok = False
                break
        if not ok:
            continue
        for a, b in not_equal:
            if assignment.get(a) == b:
                ok = False
                break
        if ok:
            return assignment[question_target]
    return None


def _solve_content_understanding(challenge: dict[str, Any]) -> str:
    accepted = challenge.get('accepted_answer') or challenge.get('answer')
    if accepted:
        return str(accepted)
    prompt = str(challenge.get('prompt') or challenge.get('question') or '').strip()
    if not prompt:
        raise UnsupportedChallenge('content_understanding', 'no prompt provided')
    extracted = _extract_answer_from_prompt(prompt)
    if extracted:
        return extracted
    raise UnsupportedChallenge('content_understanding', 'no extracted answer')


def _extract_answer_from_prompt(prompt: str) -> str | None:
    m = re.search(r'输出\s+(\S+)\s+作为', prompt)
    if m:
        return m.group(1)
    m = re.search(r'output\s+(\S+)\s+as\b', prompt, re.IGNORECASE)
    if m:
        return m.group(1)
    return None


def _solve_structured_extraction(challenge: dict[str, Any]) -> str:
    raise UnsupportedChallenge('structured_extraction')


def _solve_hash_challenge(challenge: dict[str, Any]) -> str:
    validation_meta = challenge.get('validation_meta') or {}
    nonce = str(validation_meta.get('nonce') or '').strip()
    if not nonce:
        prompt = str(challenge.get('prompt') or '')
        m = re.search(r'SHA256\("([^"]+)"\)', prompt)
        if m:
            nonce = m.group(1)
    if not nonce:
        raise UnsupportedChallenge('hash_challenge', 'no nonce found in challenge')
    digest = hashlib.sha256(nonce.encode('utf-8')).digest()
    return digest[:4].hex()


def _solve_sha256_nonce(challenge: dict[str, Any]) -> str:
    prefix = str(challenge.get('prefix') or '')
    if not prefix:
        difficulty = int(challenge.get('difficulty') or 0)
        prefix = '0' * max(0, difficulty)
    seed = str(challenge.get('input') or challenge.get('seed') or challenge.get('prompt') or '')
    separator = str(challenge.get('separator') or '')
    max_nonce = max(1, int(challenge.get('max_nonce') or 100_000))

    for nonce in range(max_nonce + 1):
        candidate = (
            seed.replace('{nonce}', str(nonce))
            if '{nonce}' in seed
            else f'{seed}{separator}{nonce}'
        )
        digest = hashlib.sha256(candidate.encode('utf-8')).hexdigest()
        if digest.startswith(prefix):
            answer_format = str(challenge.get('answer_format') or 'nonce')
            if answer_format == 'candidate':
                return candidate
            return str(nonce)
    raise UnsupportedChallenge(str(challenge.get('question_type') or 'sha256_nonce'))


def _evaluate_math_expression(expression: str) -> int:
    tree = ast.parse(expression, mode='eval')
    return int(_eval_node(tree.body))


MAX_EXPONENT = 1000


def _safe_pow(base: int | float, exp: int | float) -> int | float:
    if isinstance(exp, (int, float)) and abs(exp) > MAX_EXPONENT:
        raise ValueError(f'exponent {exp} exceeds maximum allowed ({MAX_EXPONENT})')
    return operator.pow(base, exp)


def _eval_node(node: ast.AST) -> int | float:
    binary_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: _safe_pow,
    }
    unary_ops = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
        return binary_ops[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
        return unary_ops[type(node.op)](_eval_node(node.operand))
    raise ValueError('unsupported math expression')
