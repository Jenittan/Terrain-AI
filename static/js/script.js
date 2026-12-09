(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    initMobileNav();
    initRiskCheckControls();
  });

  function initMobileNav() {
    var toggle = document.querySelector(".nav-toggle");
    var nav = document.getElementById("primary-nav");
    if (!toggle || !nav) {
      return;
    }
    toggle.addEventListener("click", function () {
      var isOpen = nav.classList.toggle("is-open");
      toggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });
  }

  function initRiskCheckControls() {
    var heroBtn = document.getElementById("hero-check-btn");
    var detectBtn = document.getElementById("detect-location-btn");
    var geoStatus = document.getElementById("geo-status");
    var lookupBtn = document.getElementById("lookup-city-btn");
    var cityInput = document.getElementById("city-input");
    var latInput = document.getElementById("lat-input");
    var lonInput = document.getElementById("lon-input");
    var locationNameInput = document.getElementById("location-name-input");
    var geocodeResults = document.getElementById("geocode-results");
    var selectedBox = document.getElementById("selected-coords-box");
    var selectedText = document.getElementById("selected-coords-text");
    var clearSelectionBtn = document.getElementById("clear-selection-btn");
    var assessForm = document.getElementById("assess-form");

    if (!assessForm) {
      return;
    }

    function setSelectedLocation(lat, lon, label) {
      latInput.value = Number(lat).toFixed(5);
      lonInput.value = Number(lon).toFixed(5);
      locationNameInput.value = label;
      selectedText.textContent = label + " (" + Number(lat).toFixed(4) + ", " + Number(lon).toFixed(4) + ")";
      selectedBox.hidden = false;
    }

    function clearSelectedLocation() {
      latInput.value = "";
      lonInput.value = "";
      locationNameInput.value = "";
      selectedText.textContent = "";
      selectedBox.hidden = true;
    }

    function renderGeocodeMessage(text) {
      geocodeResults.innerHTML = "";
      var div = document.createElement("div");
      div.className = "geocode-option";
      div.textContent = text;
      geocodeResults.appendChild(div);
      geocodeResults.hidden = false;
    }

    function requestGeolocation() {
      if (!navigator.geolocation) {
        geoStatus.textContent =
          "Browser geolocation is unavailable on this device. Please use manual location entry.";
        return;
      }

      detectBtn.disabled = true;
      geoStatus.textContent = "Requesting browser location permission...";

      navigator.geolocation.getCurrentPosition(
        function (position) {
          detectBtn.disabled = false;
          var lat = position.coords.latitude;
          var lon = position.coords.longitude;
          var label = "Detected Device Location";

          setSelectedLocation(lat, lon, label);
          geoStatus.innerHTML = "";

          var msg = document.createElement("span");
          msg.textContent =
            "Location detected: " + lat.toFixed(4) + ", " + lon.toFixed(4) + ". ";
          geoStatus.appendChild(msg);

          var assessNowBtn = document.createElement("button");
          assessNowBtn.type = "button";
          assessNowBtn.className = "link-btn";
          assessNowBtn.textContent = "Assess risk now";
          assessNowBtn.addEventListener("click", function () {
            assessForm.submit();
          });
          geoStatus.appendChild(assessNowBtn);
        },
        function (err) {
          detectBtn.disabled = false;
          if (err.code === err.PERMISSION_DENIED) {
            geoStatus.textContent =
              "Location permission was denied. Please enter your city or coordinates in Manual Location Entry.";
          } else if (err.code === err.POSITION_UNAVAILABLE) {
            geoStatus.textContent =
              "Device position is currently unavailable. Please enter your location manually.";
          } else if (err.code === err.TIMEOUT) {
            geoStatus.textContent =
              "Location request timed out. Please try again or enter your location manually.";
          } else {
            geoStatus.textContent =
              "Unable to retrieve device location. Please enter your location manually.";
          }
        },
        {
          enableHighAccuracy: false,
          timeout: 10000,
          maximumAge: 60000
        }
      );
    }

    if (heroBtn) {
      heroBtn.addEventListener("click", function () {
        var section = document.getElementById("risk-check");
        if (section) {
          section.scrollIntoView({ behavior: "smooth" });
        }
        requestGeolocation();
      });
    }

    if (detectBtn) {
      detectBtn.addEventListener("click", requestGeolocation);
    }

    if (clearSelectionBtn) {
      clearSelectionBtn.addEventListener("click", function () {
        clearSelectedLocation();
        if (geoStatus) {
          geoStatus.textContent = "Selection cleared. Detect location or enter a place name.";
        }
      });
    }

    if (cityInput) {
      cityInput.addEventListener("input", function () {
        if (latInput.value || lonInput.value) {
          clearSelectedLocation();
        }
        geocodeResults.hidden = true;
      });
    }

    if (lookupBtn && cityInput) {
      lookupBtn.addEventListener("click", function () {
        var query = cityInput.value.trim();
        if (query.length < 2) {
          renderGeocodeMessage("Please enter at least 2 characters to search.");
          return;
        }

        lookupBtn.disabled = true;
        renderGeocodeMessage("Searching locations...");

        fetch("/api/geocode?q=" + encodeURIComponent(query))
          .then(function (resp) {
            return resp.json().then(function (data) {
              return { status: resp.status, data: data };
            });
          })
          .then(function (result) {
            lookupBtn.disabled = false;
            var payload = result.data;
            if (!payload.ok) {
              renderGeocodeMessage(payload.error || "Unable to search locations.");
              return;
            }
            if (!payload.results || payload.results.length === 0) {
              renderGeocodeMessage(
                "No matching locations found. Try a nearby city or enter 'latitude, longitude'."
              );
              return;
            }

            geocodeResults.innerHTML = "";
            payload.results.forEach(function (item) {
              var btn = document.createElement("button");
              btn.type = "button";
              btn.className = "geocode-option";
              btn.textContent =
                item.display_name +
                " (" +
                Number(item.latitude).toFixed(4) +
                ", " +
                Number(item.longitude).toFixed(4) +
                ")";
              btn.addEventListener("click", function () {
                setSelectedLocation(item.latitude, item.longitude, item.display_name);
                cityInput.value = item.display_name;
                geocodeResults.hidden = true;
              });
              geocodeResults.appendChild(btn);
            });
            geocodeResults.hidden = false;
          })
          .catch(function () {
            lookupBtn.disabled = false;
            renderGeocodeMessage("Network error while looking up location. You can still submit directly.");
          });
      });
    }

    assessForm.addEventListener("submit", function (event) {
      var hasCoords = latInput.value.trim() !== "" && lonInput.value.trim() !== "";
      var hasCity = cityInput && cityInput.value.trim() !== "";
      if (!hasCoords && !hasCity) {
        event.preventDefault();
        renderGeocodeMessage(
          "Please detect your location or enter a city, town, or latitude, longitude pair before submitting."
        );
      }
    });
  }
})();
