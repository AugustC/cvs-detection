import sqlalchemy as sa
from sqlalchemy.orm import relationship
from sqlalchemy.orm import mapped_column, Mapped
from typing import List
from .base import Base
from .Task import Task
from .Annotation import Annotation


class Image(Base):
    __tablename__ = 'images'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each image in CVAT')
    frame : Mapped[int] = mapped_column(comment='Frame number of the image in the task')
    s3_path : Mapped[str] = mapped_column(comment='S3 path where the image is stored')
    cvs : Mapped[bool] = mapped_column(comment='Flag indicating if the image/task contains the CVS')
    updated_date : Mapped[sa.DateTime] = mapped_column(comment='The date the image was last updated in CVAT')

    task_id : Mapped[int] = mapped_column(sa.ForeignKey('tasks.id'))
    task : Mapped["Task"] = relationship(back_populates="images")

    annotations : Mapped[List["Annotation"]] = relationship(back_populates="image")
