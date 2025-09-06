import sqlalchemy as sa
from sqlalchemy.orm import relationship
from sqlalchemy.orm import mapped_column, Mapped
from .base import Base
from .Project import Project

class Task(Base):
    __tablename__ = 'tasks'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each task in CVAT')
    name : Mapped[str] = mapped_column(comment='Name of the task in the CVAT')
    height : Mapped[int] = mapped_column(comment='Height of the task in pixels')
    width : Mapped[int] = mapped_column(comment='Width of the task in pixels')
    updated_date : Mapped[sa.DateTime] = mapped_column(comment='The date the task was last updated in CVAT')

    project_id : Mapped[int] = mapped_column(sa.ForeignKey('projects.id'))
    project : Mapped["Project"] = relationship(back_populates="tasks")
