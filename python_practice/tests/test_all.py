# tests/test_all.py
import pytest
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from python_exercises import (
    find_duplicates,
    difference_set,
    square_tuple,
    merge_dicts,
    ToDo,
    flatten_list_once
)

# List Exercise
def test_find_duplicates():
    assert set(find_duplicates([1,2,2,3,4,4,5])) == {2,4}
    assert find_duplicates([1,2,3]) == []

# Set Exercise
def test_difference_set():
    assert difference_set({1,2,3},{2,3,4}) == {1}
    assert difference_set({1},{1}) == set()

# Tuple Exercise
def test_square_tuple():
    assert square_tuple((1,2,3)) == (1,4,9)
    assert square_tuple(()) == ()

# Dictionary Exercise
def test_merge_dicts():
    d1 = {'a':1,'b':2}
    d2 = {'b':3,'c':4}
    assert merge_dicts(d1,d2) == {'a':1,'b':5,'c':4}

# OOP Exercise
def test_todo_class():
    todo = ToDo()
    todo.add_task("task1")
    todo.add_task("task2")
    assert todo.list_tasks() == ["task1","task2"]
    todo.remove_task("task1")
    assert todo.list_tasks() == ["task2"]

# Flatten list exercise
def test_flatten_list_once():
    assert flatten_list_once([[1,2],[3,4],5]) == [1,2,3,4,5]
    assert flatten_list_once([]) == []


# 补充边界测试
@pytest.mark.parametrize('values, expected', [
    ([], set()), ([7, 7, 7, 7], {7}),
    (['a', 'b', 'a', 'b'], {'a', 'b'}),
])
def test_duplicates_edge_cases(values, expected):
    result = find_duplicates(values)
    assert set(result) == expected
    assert len(result) == len(expected)


def test_duplicate_search_preserves_input():
    values = [3, 1, 3, 2]
    find_duplicates(values)
    assert values == [3, 1, 3, 2]


def test_difference_preserves_inputs():
    a, b = {1, 2}, {2, 3}
    assert difference_set(a, b) == {1}
    assert a == {1, 2} and b == {2, 3}
    assert difference_set(set(), b) == set()


def test_square_negative_and_fractional_values():
    assert square_tuple((-2, 0, 0.5)) == (4, 0, 0.25)


def test_merge_preserves_inputs_and_handles_empty_dicts():
    a, b = {'x': -2, 'y': 0}, {'x': 2, 'z': 0.5}
    assert merge_dicts(a, b) == {'x': 0, 'y': 0, 'z': 0.5}
    assert a == {'x': -2, 'y': 0}
    assert b == {'x': 2, 'z': 0.5}
    result = merge_dicts(a, {})
    assert result == a and result is not a
    assert merge_dicts({}, b) == b


def test_todo_copy_missing_task_and_independent_instances():
    todo, other = ToDo(), ToDo()
    todo.remove_task('missing')
    todo.add_task('read')
    snapshot = todo.list_tasks()
    snapshot.append('external change')
    assert todo.list_tasks() == ['read']
    assert other.list_tasks() == []
    todo.remove_task('missing')
    assert todo.list_tasks() == ['read']


def test_todo_removes_only_one_duplicate_task():
    todo = ToDo()
    todo.add_task('read')
    todo.add_task('read')
    todo.remove_task('read')
    assert todo.list_tasks() == ['read']


def test_flatten_only_one_level_and_preserve_non_lists():
    values = [[], [1, [2, 3]], (4, 5), 'abc', 6]
    assert flatten_list_once(values) == [1, [2, 3], (4, 5), 'abc', 6]
    assert values == [[], [1, [2, 3]], (4, 5), 'abc', 6]
