"""Typed navigation rejection; no implicit retry or extra observation authority."""


class ObservationArgumentError(ValueError):
    def __init__(self, message, *, format, incompatible):
        super().__init__(message)
        self.feedback = {'effects': 'none', 'delivered': False, 'format': format,
                         'incompatible_arguments': incompatible,
                         'accepted_pagination': ['offset', 'limit'] if format == 'preview' else ['item_offset', 'item_limit'],
                         'instruction': 'Submit a new request using the selected format coordinates. No offset was silently converted or ignored.'}


class ObservationBoundsError(ValueError):
    def __init__(self, message, *, reference, pointer, requested, total, unit):
        super().__init__(message)
        self.feedback = {
            'requested_offset': requested, 'total_items': total,
            'offset_unit': unit, 'valid_offset_min': 0, 'valid_offset_max': total,
            'end_offset_is_empty': unit not in {'scalar_value', 'non_array_value'},
            'suggested_read': {'reference': reference, 'pointer': pointer,
                               'format': 'inspect', 'item_offset': 0, 'item_limit': 8},
            'instruction': 'The request was rejected; nothing was delivered. Inspect the selected source and follow its entry reads or next_read. A page-list offset counts page descriptors, not records in those pages.'}


def archive_handle(store, pages, *, metadata=None):
    """A page directory and direct initial read, with explicit navigation units."""
    index = {**(metadata or {}), 'pages': pages}
    count = sum(page['items'] for page in pages)
    reference = store.seal(index)
    return {'reference': reference, 'pointer': '/pages', 'reader': 'context.read_observation',
            'format': 'inspect', 'item_offset': 0, 'item_limit': 8,
            'total_pages': len(pages), 'total_records': count,
            'page_directory_offset_unit': 'page_descriptor',
            'first_page_read': ({'reference': pages[0]['reference'], 'pointer': '',
                                 'format': 'inspect', 'item_offset': 0, 'item_limit': 8}
                                if pages else None),
            'instruction': 'The /pages array contains page descriptors. Each descriptor has its own reference and items count. Read records using that page reference; do not use a record offset on /pages. Follow next_read rather than guessing offsets.'}
