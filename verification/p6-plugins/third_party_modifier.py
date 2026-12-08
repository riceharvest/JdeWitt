# SPDX-License-Identifier: AGPL-3.0-or-later
"""A third-party modifier, resolved by config with no core edit (Task 6.4 fixture)."""

MODIFIER = {
    'name': 'fixture-taper',
    'kind': 'profile',
    'requires': ('footprint',),
    'description': 'third-party fixture modifier: a flat profile expressed as an explicit spec',
    'flags': lambda options: {'--profile': 'manual',
                              '--profile-spec': str(options.get('spec', '0=1.0'))},
}
