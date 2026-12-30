import numpy as np
import pandas as pd

import pyFAI
import fabio

from dataclasses import dataclass, asdict, is_dataclass
from typing import ClassVar

from jolysec.sas.SAXS_Measurement import SAXS_Measurement
from jolysec.sas.ms import Ms

import h5py
import datetime
import warnings
from os.path import join
from pathlib import Path
import os
import re


@dataclass
class biosaxs13A(SAXS_Measurement):
    """
    SAXS_Measurement subclass with additional methods specific to
    integrating detector images at the 13A BioSAXS beamline of the NSRRC.

    Time conventions
    ----------------
    Every frame is identified by its ``seqi``: the number in the file name
    ``<prefix>_<seqi>.dat``.  ``first_seqi`` is the seqi of the first frame
    (0 or 1 depending on how the files were written).

        time(seqi)     = time0 + (seqi - first_seqi) * frame_time
        datetime(seqi) = h5_start + (seqi - first_seqi) * frame_time

    * time0 is the injection-relative start time from the Para*result.csv
      file (time_source='para') or 0 (time_source='frame').
    * frame_time is the h5 'frame_time' (exposure + waiting time), NOT the
      count_time (exposure only).
    """

    instrument: ClassVar[str] = "NSRRC beamline 13A"
    file_prefix: str = "HSA"

    angular_unit: str = "A"

    imagepath: str = ''
    waxs_imagepath: str = ''

    time_source: str = 'para'   # 'para' or 'frame'
    first_seqi: int = 0         # seqi of the first frame in the file names

    @classmethod
    def from_m(cls, m: SAXS_Measurement):
        """Create a biosaxs13A instance from an existing SAXS_Measurement."""
        return cls(
            path=m.path,
            filename=m.filename,
            file_prefix=m.filename.rsplit("_")[0]
        )

    # ------------------------------------------------------------------
    # seqi handling
    # ------------------------------------------------------------------
    def _seqi_files(self, path=None, file_prefix='waxs'):
        """Sorted list of (seqi, filename) for files <prefix>_<seqi>.dat."""
        src = Path(self.path) if path is None else Path(path)
        pattern = re.compile(rf"^{re.escape(file_prefix)}_(\d+)\.dat$")
        files = []
        for f in os.listdir(src):
            match = pattern.match(f)
            if match:
                files.append((int(match.group(1)), f))
        return sorted(files)

    def get_seqis(self, path=None, file_prefix='waxs'):
        """seqi numbers found in the file names, sorted."""
        return [seqi for seqi, _ in self._seqi_files(path, file_prefix)]

    def _resolve_seqis(self, seqis=None):
        if seqis is None:
            seqis = self.get_seqis()
            if len(seqis) == 0:
                # no per-frame .dat files: fall back to header frame count
                n = int(self.get_len_frames())
                seqis = range(self.first_seqi, self.first_seqi + n)
        return np.asarray(list(seqis), dtype=int)

    def get_ms(self,
               path=None, file_prefix=None,
               min_seqi=0, max_seqi=100000, q_beamstop=0.006,
               exclude_seqi=(), frame_time=None,
               angular_unit='A', time_source=None):
        """
        Load all <file_prefix>_<seqi>.dat files as an Ms collection.
        Each measurement gets .seqi, .time and .datetime assigned
        (see class docstring).  frame_time=None reads it from the h5 file.
        """
        file_prefix = 'waxs' if file_prefix is None else self.file_prefix
        SRC_DIR = Path(self.path) if path is None else Path(path)
        files = [(s, f) for s, f in self._seqi_files(SRC_DIR, file_prefix)
                 if min_seqi <= s <= max_seqi and s not in exclude_seqi]
        seqis = [s for s, _ in files]
        times = pd.Series(dtype=float)
        datetimes = {}
        if seqis:
            times = self.get_times(seqis=seqis, source=time_source,
                                   frame_time=frame_time)
            try:
                dts = self.get_datetimes(seqis=seqis, source=time_source,
                                         frame_time=frame_time)
                datetimes = dts['datetime'].to_dict()
            except (OSError, KeyError) as e:
                warnings.warn(f"Could not assign datetimes from h5: {e}")
        mlist = []
        for seqi, filename in files:
            m = SAXS_Measurement(path=SRC_DIR, filename=filename,
                                 qmin=q_beamstop, angular_unit=angular_unit)
            m.seqi = seqi
            m.time = float(times.loc[seqi])
            if seqi in datetimes:
                m.datetime = datetimes[seqi]
            mlist.append(m)
        print("got number of ms:", len(mlist))
        out = Ms(mlist)
        out.name = file_prefix
        out.min_seqi = min_seqi
        out.max_seqi = max_seqi
        return out

    # ------------------------------------------------------------------
    # file name helpers
    # ------------------------------------------------------------------
    def get_poni_filename(self, filepath=None, M=9):
        parent_dir = Path(self.path).parent
        if M == 9:
            outpath = Path(parent_dir, '9Mjolymer.poni')
        elif M == 1:
            outpath = Path(parent_dir, '1M.poni')
        return outpath

    def get_rigi_filename(self, filepath=None, buffer=False):
        header_dict = self.get_dat_header(filepath=filepath)
        rigi_name = header_dict['Sample information (beam flux)']
        if buffer:
            rigi_name = header_dict['Empty Cell information (beam flux)']
        parent_dir = Path(self.path).parent
        outpath = Path(parent_dir, rigi_name)
        return outpath

    def get_9M_filename(self, filepath=None, buffer=False):
        header_dict = self.get_dat_header(filepath=filepath)
        filename_9M = header_dict['Sample filename']
        if buffer:
            filename_9M = header_dict['Empty Cell filename']
        filename_9M = f'{filename_9M[0:3]}_master.h5'
        parent_dir = Path(self.path).parent
        outpath = Path(parent_dir, filename_9M)
        return outpath

    def get_1M_filename(self, filepath=None, buffer=False):
        header_dict = self.get_dat_header(filepath=filepath)
        filename_9M = header_dict['Sample filename']
        if buffer:
            filename_9M = header_dict['Empty Cell filename']
        filename_1M = f'{filename_9M[1:3]}{filename_9M[0]}_master.h5'
        parent_dir = Path(self.path).parent
        outpath = Path(parent_dir, filename_1M)
        return outpath

    def get_dat_header(self, filepath=None):
        if filepath is None:
            filepath = self.get_filename()
        outdict = {}
        with open(filepath) as f:
            for line in f:
                value = line.strip().split('    ')[0]
                key = line[len(value)+1::].strip()
                outdict[key] = value
                if line.replace(' ', '')=='QIERROR\n':
                    break
            return outdict

    # ------------------------------------------------------------------
    # Para file (injection-relative time)
    # ------------------------------------------------------------------
    def get_Para(self, filepath=None):
        if filepath is None:
            filepath = self.get_filename()
        filepath = Path(filepath)
        header_dict = self.get_dat_header(filepath=filepath)
        filename_9M = header_dict["Sample filename"]
        # O64_master_0001.tif -> O64
        prefix = filename_9M.split("_")[0]
        match = re.fullmatch(r"([A-Z])(\d+)", prefix)
        if match is None:
            raise ValueError(f"Could not parse sample prefix: {prefix}")
        letter, number = match.groups()
        number = int(number)
        for i in range(1, 100):
            prev_number = number - i
            prev_letter = letter
            # numbering runs 01..99 per letter: O01 -> N99 -> N98 ...
            while prev_number < 1:
                prev_number += 99
                prev_letter = chr(ord(prev_letter) - 1)
            if prev_letter < 'A':
                break
            candidate_prefix = f"{prev_letter}{prev_number:02d}"
            matches = list(
                filepath.parent.parent.glob(f"{candidate_prefix}_Para_*result.csv")
            )
            if matches:
                if i >= 5:
                    print(
                        f"WARNING: Para file is {i} samples backwards: "
                        f"{matches[0].name}"
                    )
                return pd.read_csv(matches[0])
        raise FileNotFoundError(
            f"No preceding Para result found for {prefix}"
        )

    def get_Para_time0(self, filepath=None):
        """Injection-relative time (s) of the first frame, from Para*.csv."""
        para = self.get_Para(filepath=filepath)
        filename_9M = self.get_dat_header(filepath=filepath)["Sample filename"]
        prefix = filename_9M.split("_")[0]
        row = para.loc[para["File name"].astype(str).str.strip() == prefix]
        if row.empty:
            raise ValueError(
                f"Could not find {prefix} in Para 'File name' column"
            )
        return float(row.iloc[0]["IntervalTime(s)"])

    # ------------------------------------------------------------------
    # h5 metadata
    # ------------------------------------------------------------------
    def _get_h5_filepath(self, filepath=None):
        """Path of the h5 file of the sample (or the given h5 filepath)."""
        if filepath is not None:
            return filepath
        name = self.get_dat_header()['Sample filename']
        return join(self.path, '..', name.split('_00')[0] + '.h5')

    def get_count_time(self, filepath=None):
        """
        This is the exposure time only.
        """
        filepath = self._get_h5_filepath(filepath)
        with h5py.File(filepath, 'r') as hdf:
            length = hdf['entry']['instrument']['detector']['count_time'][()]
        return float(length)

    def get_frame_time(self, filepath=None):
        """
        This is the exposure time plus the wait after it
        (the time between the starts of consecutive frames).
        """
        filepath = self._get_h5_filepath(filepath)
        with h5py.File(filepath, 'r') as hdf:
            length = hdf['entry']['instrument']['detector']['frame_time'][()]
        return float(length)

    def get_data_collection_date(self, filepath=None):
        """Start datetime of the h5 acquisition (frame 0)."""
        filepath = self._get_h5_filepath(filepath)
        with h5py.File(filepath, 'r') as hdf:
            date_bytes = hdf['entry']['instrument']['detector']['detectorSpecific']['data_collection_date'][()]
        date_str = date_bytes.decode('utf-8')
        return datetime.datetime.strptime(date_str, '%Y-%m-%dT%H:%M:%S.%f')

    def get_len_frames(self, filepath=None, buffer=False):
        header_dict = self.get_dat_header(filepath=filepath)
        out = int(header_dict['Total Frame Numbers'])
        if buffer:
            with open(self.get_rigi_filename(filepath=filepath,
                                             buffer=buffer)) as f:
                out = sum(1 for _ in f)
                out = out / 7
        return out

    # ------------------------------------------------------------------
    # unified time / datetime, indexed by seqi
    # ------------------------------------------------------------------
    def get_time0(self, source=None):
        """Time of the first frame: Para injection time or 0."""
        source = self.time_source if source is None else source
        if source == 'para':
            return self.get_Para_time0()
        if source == 'frame':
            return 0.0
        raise ValueError(f"time source must be 'para' or 'frame', got {source!r}")

    def get_times(self, seqis=None, source=None, frame_time=None):
        """
        Time in seconds per frame, as a Series indexed by seqi.

        time = time0 + (seqi - first_seqi) * frame_time
        with time0 from Para ('para') or 0 ('frame').
        """
        seqis = self._resolve_seqis(seqis)
        if frame_time is None:
            frame_time = self.get_frame_time()
        time0 = self.get_time0(source)
        times = time0 + (seqis - self.first_seqi) * float(frame_time)
        return pd.Series(times, index=pd.Index(seqis, name='seqi'), name='time')

    def get_datetimes(self, seqis=None, source=None, frame_time=None):
        """
        DataFrame indexed by seqi with columns 'time' (see get_times) and
        'datetime' (h5 start + (seqi - first_seqi) * frame_time).
        """
        seqis = self._resolve_seqis(seqis)
        if frame_time is None:
            frame_time = self.get_frame_time()
        h5_start = self.get_data_collection_date()
        times = self.get_times(seqis=seqis, source=source,
                               frame_time=frame_time)
        datetimes = [
            h5_start + datetime.timedelta(
                seconds=float((s - self.first_seqi) * frame_time))
            for s in seqis
        ]
        return pd.DataFrame({'time': times.values, 'datetime': datetimes},
                            index=times.index)

    def save_data_collection_dates(self, **kwargs):
        df = self.get_datetimes(**kwargs)
        outpath = Path(self.path) / 'data_collection_dates.dat'
        df.to_csv(outpath, sep='\t', index=True)
        return df

    # ------------------------------------------------------------------
    # images / integration
    # ------------------------------------------------------------------
    def get_filename_sasImage(self):
        with open(self.get_filename(), 'r') as f:
            lines = f.readlines()
        matched_lines = [line for line in lines if re.search('Sample filename', line)]
        filename = matched_lines[0].split()[0]
        return join(self.rawpath, filename)
        return self.imagepath

    def get_sasImage(self, filename=None, data=True, frame=None):
        if filename is None:
            if data:
                print('test', self.get_filename_sasImage())
                return fabio.open(self.get_filename_sasImage(), frame=frame).data
            else:
                return fabio.open(self.get_filename_sasImage(frame=frame))
        else:
            if data:
                return fabio.open(filename, frame=frame).data
            else:
                return fabio.open(filename, frame=frame)

    def get_rigi(self, filepath=None, buffer=False):
        header_dict = self.get_dat_header(filepath=filepath)
        len_frames = self.get_len_frames(filepath=filepath, buffer=buffer)
        civiSMPs, rigiSMPs, expSMPs = [], [], []
        with open(self.get_rigi_filename(filepath=filepath, buffer=buffer)) as rigi_file:
            for i, line in enumerate(rigi_file):
                if i < len_frames:
                    pass
                elif i < 2*len_frames:
                    civiSMPs.append(float(line))
                elif i < 3*len_frames:
                    rigiSMPs.append(float(line))
                elif i < 4*len_frames:
                    pass
                elif i < 5*len_frames:
                    expSMPs.append(float(line))
                elif i < 6*len_frames:
                    pass
        out = pd.DataFrame({'frame_number' : np.linspace(1,len_frames,
                                                         num=len(civiSMPs)),
                         'civiSMP': civiSMPs,
                         'rigiSMP': rigiSMPs,
                         'expSMP': expSMPs})
        return out

    def integrate1d(self, filename=None, waxs=False, frame=None,
                    buffer=False, npt=200, mask=None,
                    normalize_by='civi'):
        import pyFAI
        from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
        if frame is not None:
            frame += 1
        ai = AzimuthalIntegrator()
        M = 1 if waxs else 9
        ai.load(self.get_poni_filename(M=M))
        path = self.get_9M_filename(buffer=buffer)
        sasImage = self.get_sasImage(path, frame=frame)
        if waxs:
            path = self.get_1M_filename(buffer=buffer)
            sasImage = self.get_sasImage(path, frame=frame)
        data = np.asarray(sasImage.data)
        if mask is None:
            # mask = np.zeros(data.shape, dtype=bool)
            mask = np.zeros(data.shape, dtype=np.int8)
        else:
            mask = mask.copy()
        med = np.median(data)
        mad = np.median(np.abs(data - med))
        # if mad > 0:
        if mad > 0:
            mask |= np.abs(data - med) > (300 * mad)
        q, I, errI = ai.integrate1d(data, npt=npt,
                                    mask=mask,
                                    error_model='poisson',
                                    method="csr",
                                    correctSolidAngle=True)
        dat_header = self.get_dat_header()
        T = float(dat_header['Sample Transmission coefficient'])
        if buffer:
            T = float(dat_header['Empty Cell Transmission coefficient'])
        count_time = 1
        if normalize_by == 'time':
            count_time = self.get_count_time(filepath=path)
        I = I / T / count_time
        errI = errI / T / count_time
        df = pd.DataFrame({'q': q, 'I_sample': I, 'err_I_sample': errI})
        return df

    def integrade_subtract(self, filename=None, filename_buffer=None, waxs=False, frame=None,
                           npt=200, adjustTMbuffer=1.0, normalize_by='civi', mask=None):
        df_sample = self.integrate1d(filename=filename, waxs=waxs, frame=frame,
                                     npt=npt, normalize_by=normalize_by, mask=mask)
        df_buffer = self.integrate1d(filename=filename, waxs=waxs,
                                     npt=npt, buffer=True, normalize_by=normalize_by,
                                     mask=mask)
        if normalize_by == 'time':
            rigi_sample = 100000
            rigi_buffer = 100000
        elif normalize_by == 'rigi':
            df_rigi_sample = self.get_rigi()
            rigi_sample = df_rigi_sample.loc[
                df_rigi_sample.frame_number == frame + 1,  # frame numbering convention
                'rigiSMP'
            ].iloc[0]
            df_rigi_buffer = self.get_rigi(buffer=True)
            rigi_buffer = df_rigi_buffer.loc[
                df_rigi_buffer.frame_number == 1,  # frame numbering convention
                'rigiSMP'
            ].iloc[0]
        elif normalize_by == 'civi':
            df_rigi_sample = self.get_rigi()
            rigi_sample = df_rigi_sample.loc[
                df_rigi_sample.frame_number == frame + 1,  # frame numbering convention
                'civiSMP'
            ].iloc[0]
            df_rigi_buffer = self.get_rigi(buffer=True)
            rigi_buffer = df_rigi_buffer.loc[
                df_rigi_buffer.frame_number == 1,  # frame numbering convention
                'civiSMP'
            ].iloc[0]
        df = df_sample.copy()
        df['I_sample'] = df.I_sample / rigi_sample
        df['err_I_sample'] = df.err_I_sample / rigi_sample
        df['q_buffer'] = df_buffer.q
        df['I_buffer'] = df_buffer.I_sample / rigi_buffer
        df['err_I_buffer'] = df_buffer.err_I_sample / rigi_buffer
        df['I'] = df.I_sample - df.I_buffer/adjustTMbuffer
        df['err_I'] = np.sqrt(df.err_I_sample**2 + (df.err_I_buffer/adjustTMbuffer)**2)
        return df

    def psaxs_to_poni(self, psaxs_file=None, poni_filename='9Mjolymer.poni',
                  detector="Eiger9M",
                  pixel_size=75e-6):
        if psaxs_file is None:
            psaxs_file = self.get_psaxs_file()
        poni_file = Path(self.path).parent / poni_filename
        with open(psaxs_file, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        energy_keV = float(lines[3].split()[0])
        beam_x, beam_y = map(float, lines[8].split('Beam Center')[0].split())
        distance_mm = float(lines[9].split("Sample-to")[0].split()[0])
        distance = distance_mm * 1e-3
        poni1 = beam_y * pixel_size
        poni2 = beam_x * pixel_size
        wavelength = 12.39842 / energy_keV * 1e-10
        with open(poni_file, "w") as f:
            f.write(
f"""# Converted from TPS pSAXS calibration
poni_version: 2
Detector: {detector}
Detector_config: {{}}
Distance: {distance}
Poni1: {poni1}
Poni2: {poni2}
Rot1: 0.0
Rot2: 0.0
Rot3: 0.0
Wavelength: {wavelength}
""")

    def get_psaxs_file(self):
        return Path(self.path).parent / 'pSAXSpar.txt'

    def get_reject_mask(self, filename='REJECT.dat', shape=None):
        """
        Convert TPS pSAXS REJECT.dat to pyFAI boolean mask.
        Parameters
        ----------
        filename : str
            REJECT.dat file
        shape : tuple
            Detector image shape (ny, nx)
        Returns
        -------
        mask : ndarray(bool)
            True = masked pixel
        """
        if shape is None:
            path = self.get_9M_filename(buffer=False)
            shape = self.get_sasImage(path).shape
            print('shape', shape)
        mask = np.zeros(shape, dtype=bool)
        reject_path = Path(self.path).parent / filename
        with open(reject_path) as f:
            for line in f:
                if not line.strip():
                    continue
                x, y, value = line.split()
                x = int(float(x))
                y = int(float(y))
                if 0 <= y < shape[0] and 0 <= x < shape[1]:
                    mask[y, x] = True
        return mask.astype(np.int8)
