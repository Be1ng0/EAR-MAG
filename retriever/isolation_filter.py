from urllib.parse import urldefrag

from schemas.dataset_io import KBMediaItem


class IsolationFilter:
    def __init__(self, meta):
        self.urls = {
            urldefrag(url).url
            for url in meta.blocked_source_urls + meta.blocked_media_source_urls
        }
        self.records = set(meta.blocked_record_ids)
        self.videos = set(meta.blocked_video_ids)
        self.media = self.videos | set(meta.blocked_image_ids)

    def allows(self, item):
        if item.source_url and urldefrag(item.source_url).url in self.urls:
            return False
        if item.record_id in self.records:
            return False
        if isinstance(item, KBMediaItem):
            if item.media_id in self.media or item.parent_video_id in self.videos:
                return False
            if item.media_type == "video_keyframe" and self.videos and not item.parent_video_id:
                return False  # Cannot prove which video this frame came from.
        return True

    def audit(self, rows):
        bad = [r.record_id for r in rows if not self.allows(r)]
        if bad:  # Also enforce isolation under python -O.
            raise ValueError(f"Isolation violation: {bad}")
        assert not self.records.intersection(r.record_id for r in rows)
        assert not self.media.intersection(getattr(r, "media_id", None) for r in rows)
        return True
