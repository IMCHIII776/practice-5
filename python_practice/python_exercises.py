"""练习 1：Python 容器、函数和面向对象基础。"""


def find_duplicates(lst):
    """返回出现超过一次的元素，每个重复元素只返回一次，顺序不限。"""
    seen = set()
    duplicates = set()
    for item in lst:
        if item in seen:
            duplicates.add(item)
        else:
            seen.add(item)
    return list(duplicates)


def difference_set(a, b):
    """返回属于 a 而不属于 b 的元素，不修改输入集合。"""
    return a - b


def square_tuple(tpl):
    """返回各元素平方组成的新元组。"""
    return tuple(value ** 2 for value in tpl)


def merge_dicts(d1, d2):
    """合并数值字典，共同键的值相加，保留两个原字典。"""
    merged = d1.copy()
    for key, value in d2.items():
        merged[key] = merged.get(key, 0) + value
    return merged


class ToDo:
    """以列表存储任务；允许重复任务，删除时只删除第一个匹配项。"""

    def __init__(self):
        self.tasks = []

    def add_task(self, task):
        self.tasks.append(task)

    def remove_task(self, task):
        if task in self.tasks:
            self.tasks.remove(task)

    def list_tasks(self):
        return self.tasks.copy()


def flatten_list_once(lst):
    """仅展开一层 list；元组和更深层的列表保持原样。"""
    result = []
    for item in lst:
        if isinstance(item, list):
            result.extend(item)
        else:
            result.append(item)
    return result
