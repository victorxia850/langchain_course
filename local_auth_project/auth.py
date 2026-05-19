# auth.py - 使用 bcrypt 进行密码验证
import bcrypt


def verify_password(stored_password: bytes, provided_password: str) -> bool:
    """
    使用 bcrypt 验证密码。

    Args:
        stored_password: 存储的 bcrypt 哈希密码（bytes 类型）
        provided_password: 用户提供的明文密码（str 类型）

    Returns:
        bool: 密码是否匹配
    """
    if isinstance(provided_password, str):
        provided_password = provided_password.encode('utf-8')
    if isinstance(stored_password, str):
        stored_password = stored_password.encode('utf-8')
    return bcrypt.checkpw(provided_password, stored_password)


def hash_password(password: str) -> bytes:
    """
    使用 bcrypt 生成密码哈希。

    Args:
        password: 明文密码（str 类型）

    Returns:
        bytes: bcrypt 哈希后的密码
    """
    if isinstance(password, str):
        password = password.encode('utf-8')
    return bcrypt.hashpw(password, bcrypt.gensalt())
