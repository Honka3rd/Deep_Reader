"""Production note routes shared by main and isolated API tests."""
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Request
from api_schemas import NoteReadRequest, NoteSaveRequest, NoteDeleteRequest, NoteResponse
from api_validation import UnicodeSafeValidationRoute
from reading_interaction_route_support import (
    _reading_target_kwargs, _raise_reading_interaction_http_exception,
)

router = APIRouter(route_class=UnicodeSafeValidationRoute)


def get_note_coordinator(request: Request):
    coordinator = getattr(request.app.state, "note_coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="note_service_unavailable")
    return coordinator


Coordinator = Annotated[object, Depends(get_note_coordinator)]


@router.post("/documents/reading-interactions/note/read", response_model=NoteResponse)
def read_note_interaction(request: NoteReadRequest, coordinator: Coordinator):
    try:
        return coordinator.read_note(**_reading_target_kwargs(request.target))
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post("/documents/reading-interactions/note/save", response_model=NoteResponse)
def save_note_interaction(request: NoteSaveRequest, coordinator: Coordinator):
    try:
        return coordinator.save_note(
            **_reading_target_kwargs(request.target), text=request.text,
            expected_revision=request.expected_revision, mutation_id=request.mutation_id,
            target_token=request.target_token)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)


@router.post("/documents/reading-interactions/note/delete", response_model=NoteResponse)
def delete_note_interaction(request: NoteDeleteRequest, coordinator: Coordinator):
    try:
        return coordinator.delete_note(
            **_reading_target_kwargs(request.target),
            expected_revision=request.expected_revision, target_token=request.target_token)
    except Exception as error:
        _raise_reading_interaction_http_exception(error)
