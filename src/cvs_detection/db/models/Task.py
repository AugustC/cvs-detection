import sqlalchemy as sa
from sqlalchemy.orm import relationship
from sqlalchemy.orm import mapped_column, Mapped
import datetime
from typing import List, Optional
from .base import Base

class Task(Base):
    __tablename__ = 'tasks'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each task in CVAT')
    name : Mapped[str] = mapped_column(comment='Name of the task in the CVAT')
    height : Mapped[int] = mapped_column(comment='Height of the task in pixels')
    width : Mapped[int] = mapped_column(comment='Width of the task in pixels')
    updated_date : Mapped[datetime.datetime] = mapped_column(comment='The date the task was last updated in CVAT')
    source : Mapped[Optional[str]] = mapped_column(comment="Source of image, from phone or equipment")
    observation : Mapped[Optional[str]] = mapped_column(comment="Observation of the image, from phone or equipment")

    project_id : Mapped[int] = mapped_column(sa.ForeignKey('projects.id'))
    project : Mapped["Project"] = relationship(back_populates="tasks")

    images : Mapped[List["Image"]] = relationship(back_populates="task")

    @classmethod
    def from_cvat(cls, cvat_task):
        metadata = cvat_task.get_meta()
        tags = cvat_task.get_annotations().tags
        observation = tags[0].attributes[0].value if tags else None
        if observation:
            source = "equipment" if "torre" in observation.lower() else "phone"
            obs = observation.split('.')[0]
        else:
            source = "unknown"
            obs = None
        return cls(
            id=cvat_task.id,
            name=cvat_task.name,
            height=metadata['frames'][0]['height'],
            width=metadata['frames'][0]['width'],
            observation = obs,
            source = source,
            updated_date=cvat_task.updated_date,
            project_id=cvat_task.project_id
        )
