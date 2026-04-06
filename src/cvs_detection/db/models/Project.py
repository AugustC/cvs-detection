import sqlalchemy as sa
from sqlalchemy.orm import relationship
from sqlalchemy.orm import mapped_column, Mapped
from typing import List
import datetime
from .base import Base

class Project(Base):
    __tablename__ = 'projects'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each project')
    name : Mapped[str] = mapped_column(comment='Name of the project in the CVAT')
    updated_date : Mapped[datetime.datetime] = mapped_column(comment='The date the project was last updated in CVAT')

    tasks : Mapped[List["Task"]] = relationship(back_populates="project")

    @classmethod
    def from_cvat(cls, cvat_project):
        return cls(
            id=cvat_project.id,
            name=cvat_project.name,
            updated_date=cvat_project.updated_date
        )
