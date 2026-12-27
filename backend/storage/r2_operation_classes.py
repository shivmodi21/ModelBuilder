"""
Cloudflare R2 request billing classes (S3-compatible API).

This app only uses a subset. Unmapped Cloudflare operations are not issued.

Class A (billable): ListObjects, PutObject, CopyObject, multipart uploads, bucket
admin writes, etc.

Class B (billable): HeadObject, GetObject, bucket metadata reads, etc.

Free: DeleteObject, DeleteBucket, AbortMultipartUpload.
"""

# Operations this application performs (internal names → S3 API)
CLASS_A_OPERATIONS = frozenset(
    {
        "put_object",  # PutObject
        "list_objects",  # ListObjects (each paginated page)
    }
)

CLASS_B_OPERATIONS = frozenset(
    {
        "head_object",  # HeadObject
        "get_object",  # GetObject
    }
)

FREE_OPERATIONS = frozenset(
    {
        "delete_object",  # DeleteObject — no Class A/B charge
    }
)

OPERATION_FIELDS = tuple(
    sorted(CLASS_A_OPERATIONS | CLASS_B_OPERATIONS | FREE_OPERATIONS)
)


def bills_class_a(operation: str) -> bool:
    return operation in CLASS_A_OPERATIONS


def bills_class_b(operation: str) -> bool:
    return operation in CLASS_B_OPERATIONS


def is_free_operation(operation: str) -> bool:
    return operation in FREE_OPERATIONS