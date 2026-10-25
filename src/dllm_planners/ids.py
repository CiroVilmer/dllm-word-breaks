"""Id patterns shared by the api, trace and data layers."""

import re

# Sample ids (and dataset item ids, which become sample ids).
SAMPLE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
