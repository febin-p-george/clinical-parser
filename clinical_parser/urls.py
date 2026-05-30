from django.urls import path, include

urlpatterns = [
    path("", include("parser_app.urls")),
]
