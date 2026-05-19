#!/usr/bin/env python3
"""简单的命令行计算器"""


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b


def divide(a, b):
    if b == 0:
        raise ValueError("除数不能为零")
    return a / b


def calculator():
    print("=== 简单计算器 ===")
    print("支持的操作: +, -, *, /")
    print("输入 'q' 退出程序")

    while True:
        print("\n请输入表达式 (例如: 3 + 5):")
        user_input = input("> ").strip()

        if user_input.lower() == 'q':
            print("退出计算器，再见！")
            break

        parts = user_input.split()
        if len(parts) != 3:
            print("错误: 请输入格式为 '数字 操作符 数字' 的表达式")
            continue

        try:
            a = float(parts[0])
            op = parts[1]
            b = float(parts[2])
        except ValueError:
            print("错误: 请输入有效的数字")
            continue

        try:
            if op == '+':
                result = add(a, b)
            elif op == '-':
                result = subtract(a, b)
            elif op == '*':
                result = multiply(a, b)
            elif op == '/':
                result = divide(a, b)
            else:
                print(f"错误: 不支持的操作符 '{op}'")
                continue

            print(f"结果: {a} {op} {b} = {result}")

        except ValueError as e:
            print(f"错误: {e}")


if __name__ == "__main__":
    calculator()
