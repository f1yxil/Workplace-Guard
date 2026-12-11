"""One-to-one, conservative geometric matching of faces to person tracks."""

import math

from .tracking import box_iou


def contains_face(person, face):
    px, py, pw, ph = person
    fx, fy, fw, fh = face
    if min(pw, ph, fw, fh) <= 0:
        return False
    inside = px <= fx+fw/2 <= px+pw and py <= fy+fh/2 <= py+ph
    area = max(0, min(px+pw, fx+fw)-max(px, fx)) * max(0, min(py+ph, fy+fh)-max(py, fy))
    return inside and area/(fw*fh) >= .7


def associate_faces(tracks, samples, previous_faces=None):
    """Return track -> face index and ambiguous IDs, never duplicate a face.

    Spatial history breaks ordinary overlapping-person ties. Near-equal choices
    remain unassigned; callers preserve bounded identity hold on uncertainty.
    No identity embedding enters the matching score.
    """
    previous_faces = previous_faces or {}
    by_face, by_track = {}, {track.track_id: [] for track in tracks}
    for index, sample in enumerate(samples):
        choices = []
        for track in tracks:
            person = track.detection.box
            if not contains_face(person, sample.box):
                continue
            px, py, pw, ph = person
            fx, fy, fw, fh = sample.box
            distance = math.hypot((fx+fw/2-(px+pw/2))/pw,
                                  (fy+fh/2-(py+ph*.22))/ph)
            score = 1-distance
            if track.track_id in previous_faces:
                score += .45*box_iou(previous_faces[track.track_id], sample.box)
            choices.append((score, track.track_id))
            by_track[track.track_id].append((score, index))
        by_face[index] = sorted(choices, reverse=True)
    matches, ambiguous = {}, set()
    for index, choices in by_face.items():
        if not choices:
            continue
        score, track_id = choices[0]
        alternatives = sorted(by_track[track_id], reverse=True)
        if (len(choices) > 1 and score-choices[1][0] < .12
                or len(alternatives) > 1 and (len(tracks) == 1
                    or alternatives[0][0]-alternatives[1][0] < .12)
                or alternatives[0][1] != index):
            ambiguous.update(tid for _, tid in choices)
            continue
        matches[track_id] = index
    # A track with a confidently unique match is unaffected by another person's
    # ambiguous face. Each returned face index is used at most once.
    ambiguous.difference_update(matches)
    return matches, ambiguous
